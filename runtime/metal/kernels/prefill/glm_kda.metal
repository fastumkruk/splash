#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/rms_inverse.h"

// GLM-5.3-Flash's KDA linear attention (ops/Kda.cpp): the GDN family's
// kernels (kernels/prefill/gdn.metal) over its geometry, 64 key and value
// heads of 128, with a decay gate per channel rather than a scalar per
// value head, floored by kda_gate_lower_bound before its sigmoid
// (metal/abi/GlmKda.h), and the L2 norm of q and k rather than their RMS
// norm. Its packed rows follow the GDN convention: the q, k and v channels
// the convolution reads, the output gate z, beta and the decay gate f.

constant constexpr uint KdaScanBlock = 16;

// Prepares one token of one key head: causal convolution, SiLU, the q/k L2
// norm and the per-channel decay and beta gates. Mirrors gdn_prepare_prefill_phase;
// where the GDN's are RMS-normed and scaled, the KDA's are L2-normed.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim, uint PackedWidth>
inline void kda_prepare_prefill_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const bfloat *conv_state_in, device bfloat *conv_state_out,
    device bfloat *q, device bfloat *k, device bfloat *v,
    device const float *a_scale, device const float *dt_bias,
    device float *decay, device bfloat *beta,
    constant GDNPrefillParams &params, float lower_bound, threadgroup float *reductions,
    uint task, uint thread_index, uint lane, uint simd_group) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint FOffset = BOffset + ValueHeads;
  static_assert(HeadDim == 4 * 32, "one simdgroup per 32 head dimensions");
  const uint token = task / KeyHeads;
  const uint key_head = task % KeyHeads;
  const uint query_channel = key_head * HeadDim + thread_index;
  const uint key_channel = KeyWidth + query_channel;
  const uint value_channel =
      2 * KeyWidth + key_head * HeadsPerKey * HeadDim + thread_index;

  const GdnConvTaps taps = gdn_conv_taps(
      packed, PackedWidth, gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, 0), token);
  const float query = float(gdn_conv_silu(taps, conv_weights, query_channel));
  const float key = float(gdn_conv_silu(taps, conv_weights, key_channel));
  const float query_sum = simd_sum(query * query);
  const float key_sum = simd_sum(key * key);
  if (lane == 0) {
    reductions[simd_group] = query_sum;
    reductions[4 + simd_group] = key_sum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0) {
    reductions[0] = rsqrt(reductions[0] + reductions[1] + reductions[2] +
                          reductions[3] + kRmsEpsilon);
    reductions[4] = rsqrt(reductions[4] + reductions[5] + reductions[6] +
                          reductions[7] + kRmsEpsilon);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const ulong key_row = ulong(token) * KeyWidth;
  q[key_row + query_channel] = bfloat(query * reductions[0]);
  k[key_row + key_channel] = bfloat(key * reductions[4]);
  for (uint head = 0; head < HeadsPerKey; ++head) {
    const uint channel = value_channel + head * HeadDim;
    v[ulong(token) * ValueWidth + channel - 2 * KeyWidth] =
        gdn_conv_silu(taps, conv_weights, channel);
  }
  if (thread_index < HeadsPerKey) {
    const uint head = key_head * HeadsPerKey + thread_index;
    const uint gate = token * ValueHeads + head;
    beta[gate] = bfloat(splash_sigmoid(float(packed[ulong(token) * PackedWidth + BOffset + head])));
  }
  // Every channel's decay of the token's key head, from its packed f and the
  // channel's time bias.
  for (uint c = thread_index; c < HeadDim; c += 128) {
    const uint channel = key_head * HeadDim + c;
    const float x = float(packed[ulong(token) * PackedWidth + FOffset + channel]) +
                    dt_bias[channel];
    decay[ulong(token) * ValueWidth + channel] =
        fast::exp(lower_bound * splash_sigmoid(-a_scale[key_head] * x));
  }
  if (token == 0) {
    const GdnConvHistory carry =
        gdn_conv_history(conv_state_in, packed, ConvDim, PackedWidth, params.tokens);
    for (uint row = 0; row < SPLASH_GDN_CONVOLUTION_TAPS - 1; ++row) {
      for (uint head = 0; head < HeadsPerKey + 2; ++head) {
        const uint channel = head == 0   ? query_channel
                             : head == 1 ? key_channel
                                         : value_channel + (head - 2) * HeadDim;
        conv_state_out[row * ConvDim + channel] = carry.at(row, channel);
      }
    }
  }
}

#define KDA_PREPARE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth) \
  kernel void Name(                                                                          \
      device const bfloat *packed [[buffer(0)]],                                             \
      device const bfloat *conv_weights [[buffer(1)]],                                       \
      device const bfloat *conv_state_in [[buffer(2)]],                                      \
      device bfloat *conv_state_out [[buffer(3)]],                                           \
      device bfloat *q [[buffer(4)]], device bfloat *k [[buffer(5)]],                        \
      device bfloat *v [[buffer(6)]],                                                        \
      device const float *a_scale [[buffer(7)]],                                             \
      device const float *dt_bias [[buffer(8)]],                                             \
      device float *decay [[buffer(9)]], device bfloat *beta [[buffer(10)]],                 \
      constant KdaPrefillParams &params [[buffer(11)]],                                      \
      uint task [[threadgroup_position_in_grid]],                                            \
      uint thread_index [[thread_index_in_threadgroup]],                                     \
      uint lane [[thread_index_in_simdgroup]],                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup float reductions[8];                                                         \
    kda_prepare_prefill_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(          \
        packed, conv_weights, conv_state_in, conv_state_out, q, k, v, a_scale,               \
        dt_bias, decay, beta, params.prefill, params.lower_bound, reductions, task,          \
        thread_index, lane, simd_group);                                                     \
  }

KDA_PREPARE_PREFILL_ENTRY(prefill_kda_prepare, 64, 64, 128, 24576, 41024)
#undef KDA_PREPARE_PREFILL_ENTRY

// One threadgroup carries SPLASH_GDN_SCAN_STATE_ROWS rows of a value head's
// 128 x 128 recurrent state through the whole chunk in fp32, token by token,
// as gdn_scan_prefill_phase, but the decay gate is per channel of the head's
// key dimension: S[r][c] = decay[c] S[r][c]; m[r] = sum_c S[r][c] k[c];
// S[r][c] += k[c] (v[r] - m[r]) beta; o[r] = sum_c S[r][c] q[c].
template <uint KeyHeads, uint ValueHeads, uint HeadDim, class State>
inline void kda_scan_prefill_phase(
    device const bfloat *q, device const bfloat *k, device const bfloat *v,
    device const float *decay, device const bfloat *beta,
    device const State *state_in, device State *state_out,
    device bfloat *output, uint tokens, threadgroup float *keys,
    threadgroup float *queries, threadgroup float *values,
    threadgroup float *decays, threadgroup float *gates, uint group,
    uint thread_index, uint lane, uint simd_group) {
  constexpr uint Columns = 16;
  constexpr uint LanesPerRow = HeadDim / Columns;
  constexpr uint Rows = SPLASH_GDN_SCAN_STATE_ROWS;
  constexpr uint Threads = SPLASH_GDN_SCAN_THREADS;
  constexpr uint Block = KdaScanBlock;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint GroupsPerHead = HeadDim / Rows;
  static_assert(Rows == (Threads / 32) * (32 / LanesPerRow),
                "the simdgroups of a threadgroup cover its state rows");
  static_assert(Block * HeadDim == Threads * 16,
                "every thread stages sixteen keys and sixteen queries");
  static_assert(Block * Rows == 32 * 8,
                "the first simdgroup stages the value block");

  const uint value_head = group / GroupsPerHead;
  const uint key_head = value_head / HeadsPerKey;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint row = simd_group * (32 / LanesPerRow) + lane / LanesPerRow;
  const uint column = (lane % LanesPerRow) * Columns;
  const ulong state_base =
      (ulong(value_head) * HeadDim + row_base + row) * HeadDim + column;

  float4 state[Columns / 4];
  for (uint c = 0; c < Columns / 4; ++c) {
    state[c] = float4(
        reinterpret_cast<device const vec<State, 4> *>(state_in + state_base)[c]);
  }

  bfloat4 key_fetch[2][2] = {}, query_fetch[2][2] = {}, value_fetch[2] = {};
  float decay_fetch[Columns] = {}, beta_fetch = 0.0f;
  auto fetch = [&](uint start) {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      const uint token = start + element / HeadDim;
      if (token < tokens) {
        const ulong base =
            (ulong(token) * KeyHeads + key_head) * HeadDim + element % HeadDim;
        for (uint h = 0; h < 2; ++h) {
          key_fetch[n][h] = reinterpret_cast<device const bfloat4 *>(k + base)[h];
          query_fetch[n][h] =
              reinterpret_cast<device const bfloat4 *>(q + base)[h];
        }
      }
    }
    if (thread_index < 32) {
      const uint element = thread_index * 8;
      const uint token = start + element / Rows;
      if (token < tokens) {
        const ulong base = (ulong(token) * ValueHeads + value_head) * HeadDim +
                           row_base + element % Rows;
        for (uint h = 0; h < 2; ++h)
          value_fetch[h] = reinterpret_cast<device const bfloat4 *>(v + base)[h];
      }
    }
    // This thread's sixteen decay channels of its tokens of the block, as
    // its keys: thread t's token start + t / (HeadDim / Columns).
    if (start + thread_index / LanesPerRow < tokens) {
      const uint token = start + thread_index / LanesPerRow;
      const uint channel = (thread_index % LanesPerRow) * Columns;
      const ulong base = ulong(token) * ValueHeads + key_head;
      for (uint c = 0; c < Columns; ++c)
        decay_fetch[c] = decay[base * HeadDim + channel + c];
    }
    if (thread_index < Block && start + thread_index < tokens) {
      const uint gate = (start + thread_index) * ValueHeads + value_head;
      beta_fetch = float(beta[gate]);
    }
  };
  auto stage = [&]() {
    for (uint n = 0; n < 2; ++n) {
      const uint element = (n * Threads + thread_index) * 8;
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup float4 *>(keys + element)[h] =
            float4(key_fetch[n][h]);
        reinterpret_cast<threadgroup float4 *>(queries + element)[h] =
            float4(query_fetch[n][h]);
      }
    }
    if (thread_index < 32) {
      for (uint h = 0; h < 2; ++h) {
        reinterpret_cast<threadgroup float4 *>(values + thread_index * 8)[h] =
            float4(value_fetch[h]);
      }
    }
    // Decay staged as the keys are: thread t stages Columns channels of the
    // token t / LanesPerRow, at its lanes' columns.
    const uint staged_token = thread_index / LanesPerRow;
    const uint staged_column = (thread_index % LanesPerRow) * Columns;
    for (uint c = 0; c < Columns; ++c)
      decays[staged_token * HeadDim + staged_column + c] = decay_fetch[c];
    if (thread_index < Block) {
      gates[thread_index] = beta_fetch;
    }
  };

  fetch(0);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint start = 0; start < tokens; start += Block) {
    const bool more = start + Block < tokens;
    if (more)
      fetch(start + Block);
    const uint count = min(Block, tokens - start);
    for (uint t = 0; t < count; ++t) {
      const float b = gates[t];
      const threadgroup float4 *key = reinterpret_cast<const threadgroup float4 *>(
          keys + t * HeadDim + column);
      const threadgroup float4 *query =
          reinterpret_cast<const threadgroup float4 *>(queries + t * HeadDim +
                                                       column);
      const threadgroup float4 *decay_row =
          reinterpret_cast<const threadgroup float4 *>(decays + t * HeadDim +
                                                       column);
      float4 partial = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] *= decay_row[c];
        partial = fma(state[c], key[c], partial);
      }
      float memory = (partial.x + partial.y) + (partial.z + partial.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        memory += simd_shuffle_xor(memory, s);
      const float delta = (values[t * Rows + row] - memory) * b;
      partial = 0.0f;
      for (uint c = 0; c < Columns / 4; ++c) {
        state[c] = fma(key[c], delta, state[c]);
        partial = fma(state[c], query[c], partial);
      }
      float result = (partial.x + partial.y) + (partial.z + partial.w);
      for (uint s = 1; s < LanesPerRow; s <<= 1)
        result += simd_shuffle_xor(result, s);
      if (lane % LanesPerRow == 0) {
        output[(ulong(start + t) * ValueHeads + value_head) * HeadDim +
               row_base + row] = bfloat(result);
      }
    }
    if (more) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint c = 0; c < Columns / 4; ++c) {
    reinterpret_cast<device vec<State, 4> *>(state_out + state_base)[c] =
        vec<State, 4>(state[c]);
  }
}

#define KDA_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, State)    \
  kernel void Name(                                                            \
      device const bfloat *q [[buffer(0)]],                                    \
      device const bfloat *k [[buffer(1)]],                                    \
      device const bfloat *v [[buffer(2)]],                                    \
      device const float *decay [[buffer(3)]],                                 \
      device const bfloat *beta [[buffer(4)]],                                 \
      device const State *state_in [[buffer(5)]],                              \
      device State *state_out [[buffer(6)]],                                   \
      device bfloat *output [[buffer(7)]],                                     \
      constant GDNPrefillParams &params [[buffer(8)]],                         \
      uint group [[threadgroup_position_in_grid]],                             \
      uint thread_index [[thread_index_in_threadgroup]],                       \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                    \
    threadgroup float keys[KdaScanBlock * HeadDim];                            \
    threadgroup float queries[KdaScanBlock * HeadDim];                         \
    threadgroup float values[KdaScanBlock * SPLASH_GDN_SCAN_STATE_ROWS];       \
    threadgroup float decays[KdaScanBlock * HeadDim];                          \
    threadgroup float gates[KdaScanBlock];                                     \
    kda_scan_prefill_phase<KeyHeads, ValueHeads, HeadDim, State>(              \
        q, k, v, decay, beta, state_in, state_out, output, params.tokens,      \
        keys, queries, values, decays, gates, group, thread_index, lane,       \
        simd_group);                                                           \
  }
#define KDA_SCAN_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim)            \
  KDA_SCAN_PREFILL_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, float)          \
  KDA_SCAN_PREFILL_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim,    \
                          bfloat)

KDA_SCAN_PREFILL_ENTRY(prefill_kda_scan, 64, 64, 128)
#undef KDA_SCAN_PREFILL_ENTRY
#undef KDA_SCAN_PREFILL_KERNEL

// The gated norm of a head's recurrent rows, the GDN's gate phase over GLM's
// geometry: GLM's F32 norm weights and the sigmoid output gate
// (GDNGatePrefillParams GDN_SIGMOID_GATE, which ops::Kda sets).
#define KDA_GATE_PREFILL_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  kernel void Name(                                                                          \
      device const bfloat *recurrent [[buffer(0)]],                                          \
      device const bfloat *packed [[buffer(1)]],                                             \
      device const W *norm_weight [[buffer(2)]],                                             \
      device bfloat *hidden [[buffer(3)]],                                                   \
      constant GDNGatePrefillParams &params [[buffer(4)]],                                   \
      uint task [[threadgroup_position_in_grid]],                                            \
      uint thread_index [[thread_index_in_threadgroup]],                                     \
      uint lane [[thread_index_in_simdgroup]],                                               \
      uint simd_group [[simdgroup_index_in_threadgroup]]) {                                  \
    threadgroup float reductions[4];                                                         \
    gdn_gate_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth>(                     \
        recurrent, packed, norm_weight, hidden, task,                                        \
        (params.flags & GDN_TILED_HEADS) != 0, reductions, thread_index,                     \
        lane, simd_group, (params.flags & GDN_SIGMOID_GATE) != 0);                           \
  }

KDA_GATE_PREFILL_ENTRY(prefill_kda_gate_f32, 64, 64, 128, 24576, 41024, float)
#undef KDA_GATE_PREFILL_ENTRY
