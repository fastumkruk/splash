#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/gdn_primitives.h"
#include "metal/kernels/common/gguf_sgmatrix.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/state_codec.h"

// GLM-5.3-Flash's KDA decode kernels (ops/Kda.cpp), the GDN family's
// (kernels/decode/gdn.metal) with a decay gate per channel of a value head
// rather than a scalar per head, floored by KdaDecodeBatchParams::lower_bound
// before its sigmoid, and the L2 norm of q and k rather than their RMS norm
// with the 1/128 and 1/sqrt(128) scales. Its packed rows follow the GDN convention
// (kernels/prefill/glm_kda.metal): q/k/v the convolution reads, z, beta, f.
//
// The per-channel decay doubles a block's gates memory (Rows x HeadDim fp32
// against the GDN's Rows scalars), so the kernels hold the narrow blocks of
// SPLASH_GDN_NARROW_ROWS rows only: at sixteen rows the threadgroup operands
// would pass 40 KB, over Apple silicon's 32 KB. The plan splits a lane's
// verify rows into eight-row blocks, which the acceptance-heavy lanes take
// two of; the fold alone (kda_fold_phase) still holds a step's whole tape of
// SPLASH_TARGET_VERIFY_ROWS rows, its pending rows alone under the limit.
constant uint kDecodeSimdgroups = 8;

// The k, v and gates of one value head's rows a lane folds into its state,
// up to Rows of them: a step's pending rows, or the rows a fold alone folds.
// The decay gate is per channel, the GDN's scalar per row.
template <uint HeadDim, uint Rows> struct KdaPendingShared {
  bfloat keys[Rows * HeadDim];
  bfloat values[Rows * HeadDim];
  float decay[Rows * HeadDim];
  bfloat beta[Rows];
};

// The threadgroup operands of one value head, the GDN's GdnDecodeShared with
// the decay gate per channel of every row.
template <uint HeadDim, uint Rows> struct KdaDecodeShared {
  static_assert(Rows % kDecodeSimdgroups == 0 && Rows <= SPLASH_TARGET_VERIFY_ROWS && Rows <= 32,
                "whole rows a simdgroup, and a lane of the simdgroup a row");
  // The rows each simdgroup holds.
  static constexpr constant uint Passes = Rows / kDecodeSimdgroups;
  bfloat queries[Rows * HeadDim];
  bfloat keys[Rows * HeadDim];
  bfloat values[HeadDim * Rows];
  bfloat rows[Rows * HeadDim];
  float decay[Rows * HeadDim];
  bfloat beta[Rows];
  uint paths[Rows];
  float coefficients[Rows * Rows];
  KdaPendingShared<HeadDim, Rows> pending;
};

// One layer's tape of one lane's step (metal/abi/GlmKda.h): the rows'
// convolution inputs, their k rows (each key head's) then v rows, the decay
// of every channel and beta.
struct KdaTape {
  device bfloat *inputs;
  device bfloat *kv;
  device float *decay;
  device bfloat *beta;
};

template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim>
inline KdaTape kda_tape(device uchar *tape, ulong offset) {
  constexpr uint KvWidth = (KeyHeads + ValueHeads) * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  device uchar *layer = tape + offset;
  return {reinterpret_cast<device bfloat *>(layer),
          reinterpret_cast<device bfloat *>(layer + kda_tape_kv_offset(ConvDim)),
          reinterpret_cast<device float *>(layer + kda_tape_decay_offset(ConvDim, KvWidth)),
          reinterpret_cast<device bfloat *>(
              layer + kda_tape_beta_offset(ConvDim, KvWidth, ValueWidth))};
}

// Tape row `row`, one value head's k, v and gates of it, to row `token` of
// threadgroup memory: one simdgroup per row, channels 32g + lane.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint Rows>
inline void kda_load_pending(KdaTape tape, threadgroup KdaPendingShared<HeadDim, Rows> &pending, uint token,
                             uint row, uint value_head, uint lane) {
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  // The head's k and v columns of a tape row.
  const uint k_column = value_head / (ValueHeads / KeyHeads) * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;
  for (uint g = 0; g < HeadDim / 32; ++g) {
    pending.keys[token * HeadDim + 32 * g + lane] = tape.kv[row * KvWidth + k_column + 32 * g];
    pending.values[token * HeadDim + 32 * g + lane] = tape.kv[row * KvWidth + v_column + 32 * g];
    pending.decay[token * HeadDim + 32 * g + lane] =
        tape.decay[ulong(row) * ValueWidth + value_head * HeadDim + 32 * g + lane];
  }
  if (lane == 0) {
    pending.beta[token] = tape.beta[row * ValueHeads + value_head];
  }
}

// The path of a block row from the anchor (metal/abi/VerifyTree.h): its
// ancestors, of the rows before it.
inline uint kda_decode_path(device const SplashTreeRow *tree, uint row) {
  return tree[row].ancestors & ((2u << row) - 1u);
}

// The `rows` rows' conv+SiLU, q/k L2 norms and gates for one value head, the
// GDN's prologue with the KDA gates: beta = sigmoid(b) a scalar per head,
// decay = exp(bound * sigmoid(-a * x)) per channel, x the packed row's f plus
// the channel's time bias, a the key head's decay weight and bound the
// lower_bound; GLM's dt bias is F32 per channel where the GDN's is bf16 per
// head. The norms are the L2 ones (rsqrt(sum + eps)), without the GDN's
// 1/128 and 1/sqrt(128) scales.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows>
inline void kda_decode_prologue(
    device const bfloat *packed, device const bfloat *conv_weights,
    GdnConvHistory history, uint pending_path, device bfloat *conv_state_out,
    KdaTape pending_tape, KdaTape step_tape, device const SplashTreeRow *tree,
    uint rows, device const float *a_scale, device const float *dt_bias,
    float lower_bound, threadgroup KdaDecodeShared<HeadDim, Rows> &shared,
    uint value_head, uint lane, uint simd_group) {
  constexpr uint Taps = SPLASH_GDN_CONVOLUTION_TAPS;
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueWidth;
  constexpr uint BOffset = ConvDim + ValueWidth;
  constexpr uint FOffset = BOffset + ValueHeads;
  constexpr uint Groups = HeadDim / 32;
  static_assert(HeadDim == 128, "four channels per lane");
  const uint key_head = value_head / HeadsPerKey;
  // The key head's q/k rows and conv carry are shared by HeadsPerKey value
  // heads; the first of them writes the shared copies.
  const bool shared_writer = value_head % HeadsPerKey == 0;
  const bool carrier = simd_group < Taps - 1;
  const uint q_channel = key_head * HeadDim + lane;
  const uint k_channel = KeyWidth + q_channel;
  const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
  // The head's k and v columns of a tape row.
  const uint k_column = key_head * HeadDim + lane;
  const uint v_column = KeyWidth + value_head * HeadDim + lane;

  // The carried rows, as the GDN's prologue: loaded before the rows' passes,
  // stored after (Apple9 miscompiles a carry loaded and stored within the
  // first pass).
  bfloat carry_v[Groups], carry_q[Groups], carry_k[Groups];
  if (carrier) {
    for (uint g = 0; g < Groups; ++g) {
      carry_v[g] = history.at(simd_group, v_channel + 32 * g);
      carry_q[g] = shared_writer ? history.at(simd_group, q_channel + 32 * g) : bfloat(0.0f);
      carry_k[g] = shared_writer ? history.at(simd_group, k_channel + 32 * g) : bfloat(0.0f);
    }
  }
  for (uint pass = 0; pass < KdaDecodeShared<HeadDim, Rows>::Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    // Pending row `token` is the pending path's row at that depth.
    if (token < uint(popcount(pending_path)))
      kda_load_pending<KeyHeads, ValueHeads, HeadDim, Rows>(
          pending_tape, shared.pending, token, splash_path_row(pending_path, token), value_head, lane);

    // A simdgroup past the block's rows computes the block's last row again
    // and writes none of it, as the GDN's prologue.
    const uint computed = min(token, rows - 1);
    const bool writes = token < rows;
    // The block rows of the row's last Taps path tokens, its own last, and
    // its depth, at which its convolution taps the history.
    const uint path = kda_decode_path(tree, computed);
    uint path_rows[Taps];
    for (uint tap = Taps, up = path; tap-- > 0;) {
      path_rows[tap] = up ? 31 - clz(up) : 0;
      up &= ~(1u << path_rows[tap]);
    }
    const GdnConvTaps taps = gdn_conv_taps(packed, PackedWidth, history, popcount(path) - 1, path_rows);
    float q[Groups], k[Groups];
    bfloat v[Groups];
    for (uint g = 0; g < Groups; ++g) {
      q[g] = float(gdn_conv_silu(taps, conv_weights, q_channel + 32 * g));
      k[g] = float(gdn_conv_silu(taps, conv_weights, k_channel + 32 * g));
      v[g] = gdn_conv_silu(taps, conv_weights, v_channel + 32 * g);
    }
    float q_sum = 0.0f, k_sum = 0.0f;
    for (uint g = 0; g < Groups; ++g) {
      q_sum += simd_sum(q[g] * q[g]);
      k_sum += simd_sum(k[g] * k[g]);
    }
    const float q_scale = rsqrt(q_sum + kRmsEpsilon);
    const float k_scale = rsqrt(k_sum + kRmsEpsilon);
    device const bfloat *inputs = packed + computed * PackedWidth;
    const float head_decay = a_scale[key_head];
    for (uint g = 0; g < Groups; ++g) {
      const uint dim = 32 * g + lane;
      const bfloat query = bfloat(q[g] * q_scale);
      const bfloat key = bfloat(k[g] * k_scale);
      // The channel's decay gate: x the packed f plus the channel's time
      // bias, a the key head's decay weight, floored by the lower bound.
      const uint f_channel = value_head * HeadDim + dim;
      const float x = float(inputs[FOffset + f_channel]) + dt_bias[f_channel];
      const float decay = fast::exp(lower_bound * splash_sigmoid(-head_decay * x));
      if (writes) {
        shared.queries[token * HeadDim + dim] = query;
        shared.keys[token * HeadDim + dim] = key;
        shared.values[dim * Rows + token] = v[g];
        shared.decay[token * HeadDim + dim] = decay;
        step_tape.decay[ulong(token) * ValueWidth + f_channel] = decay;
        step_tape.inputs[token * ConvDim + v_channel + 32 * g] =
            inputs[v_channel + 32 * g];
        step_tape.kv[token * KvWidth + v_column + 32 * g] = v[g];
        if (shared_writer) {
          step_tape.inputs[token * ConvDim + q_channel + 32 * g] =
              inputs[q_channel + 32 * g];
          step_tape.inputs[token * ConvDim + k_channel + 32 * g] =
              inputs[k_channel + 32 * g];
          step_tape.kv[token * KvWidth + k_column + 32 * g] = key;
        }
      }
    }
    if (lane == 0) {
      const bfloat beta = bfloat(splash_sigmoid(float(inputs[BOffset + value_head])));
      if (writes) {
        step_tape.beta[token * ValueHeads + value_head] = beta;
        shared.beta[token] = beta;
        shared.paths[token] = path;
      }
    }
  }
  if (carrier) {
    for (uint g = 0; g < Groups; ++g) {
      conv_state_out[simd_group * ConvDim + v_channel + 32 * g] = carry_v[g];
      if (shared_writer) {
        conv_state_out[simd_group * ConvDim + q_channel + 32 * g] = carry_q[g];
        conv_state_out[simd_group * ConvDim + k_channel + 32 * g] = carry_k[g];
      }
    }
  }
}

// Folds the first `rows` rows of `pending` into RowsInFlight state rows of a
// value head, the GDN's fold with the decay gate per channel of the head's
// key dimension.
template <uint HeadDim, uint Rows, uint RowsInFlight>
inline void kda_fold_rows(thread float (&state)[RowsInFlight][4],
                          threadgroup const KdaPendingShared<HeadDim, Rows> &pending,
                          uint rows, thread const uint (&value_dim)[RowsInFlight],
                          uint lane) {
  for (uint token = 0; token < rows; ++token) {
    const float b = float(pending.beta[token]);
    threadgroup const bfloat *key =
        pending.keys + token * HeadDim + lane * 4;
    threadgroup const float *decay = pending.decay + token * HeadDim + lane * 4;
    float memory[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r) {
      memory[r] = 0.0f;
      for (uint i = 0; i < 4; ++i) {
        state[r][i] *= decay[i];
        memory[r] += state[r][i] * float(key[i]);
      }
      memory[r] = simd_sum(memory[r]);
    }
    for (uint r = 0; r < RowsInFlight; ++r) {
      const float delta =
          (float(pending.values[token * HeadDim + value_dim[r]]) -
           memory[r]) *
          b;
      for (uint i = 0; i < 4; ++i)
        state[r][i] += float(key[i]) * delta;
    }
  }
}

// Delta-rule recurrence over 128 state rows, four fp32 columns per lane, the
// GDN's scan with the decay gate per channel.
template <uint HeadDim, uint Rows, uint RowsInFlight, bool Tree, class State>
inline void kda_decode_scan(device const State *state_in,
                            device State *state_out,
                            threadgroup KdaDecodeShared<HeadDim, Rows> &shared,
                            uint pending, uint rows, uint value_head,
                            uint lane, uint simd_group) {
  constexpr uint Batches = HeadDim / kDecodeSimdgroups;
  static_assert(Batches % RowsInFlight == 0, "rows in flight tile the head");
  const auto base = [&](uint batch, uint r) {
    const uint value_dim = (batch + r) * kDecodeSimdgroups + simd_group;
    return (ulong(value_head) * HeadDim + value_dim) * HeadDim + lane * 4;
  };
  threadgroup const float *transformed =
      reinterpret_cast<threadgroup const float *>(shared.queries);
  float state[RowsInFlight][4];
  for (uint r = 0; r < RowsInFlight; ++r)
    for (uint i = 0; i < 4; ++i)
      state[r][i] = float(state_in[base(0, r) + i]);
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    uint value_dim[RowsInFlight];
    for (uint r = 0; r < RowsInFlight; ++r)
      value_dim[r] = (batch + r) * kDecodeSimdgroups + simd_group;
    kda_fold_rows<HeadDim, Rows, RowsInFlight>(state, shared.pending, pending, value_dim, lane);
    float upcoming[RowsInFlight][4] = {};
    if (batch + RowsInFlight < Batches) {
      for (uint r = 0; r < RowsInFlight; ++r)
        for (uint i = 0; i < 4; ++i)
          upcoming[r][i] = float(state_in[base(batch + RowsInFlight, r) + i]);
    }
    for (uint r = 0; r < RowsInFlight; ++r)
      for (uint i = 0; i < 4; ++i)
        state_out[base(batch, r) + i] = State(state[r][i]);
    // A tree lane's value of each of the batch's state rows, as the GDN's
    // scan reads it (once a batch for 16-row kernels, once a row for 8-row
    // ones; KDA's blocks are eight rows, so once a row on the row's path).
    constexpr bool kValuesOnce = Rows == 16;
    float lane_values[RowsInFlight];
    if constexpr (Tree && kValuesOnce)
      for (uint r = 0; r < RowsInFlight; ++r)
        lane_values[r] = float(shared.values[value_dim[r] * Rows + lane % Rows]);
    for (uint token = 0; token < Rows; ++token) {
      if (token == rows)
        break;
      float result[RowsInFlight];
      if constexpr (Tree) {
        // The path's terms, a lane per row of the block, beside the
        // committed state's product with the transformed query.
        threadgroup const float *query = transformed + token * HeadDim + lane * 4;
        const uint row = lane % Rows;
        const bool on_path = lane < Rows && (shared.paths[token] >> row & 1);
        const float coefficient = shared.coefficients[token * Rows + row];
        for (uint r = 0; r < RowsInFlight; ++r) {
          if constexpr (kValuesOnce)
            result[r] = on_path ? coefficient * lane_values[r] : 0.0f;
          else
            result[r] = on_path ? coefficient * float(shared.values[value_dim[r] * Rows + row]) : 0.0f;
          for (uint i = 0; i < 4; ++i)
            result[r] += state[r][i] * query[i];
          result[r] = simd_sum(result[r]);
        }
      } else {
        const float b = float(shared.beta[token]);
        threadgroup const bfloat *key = shared.keys + token * HeadDim + lane * 4;
        threadgroup const float *decay = shared.decay + token * HeadDim + lane * 4;
        threadgroup const bfloat *query =
            shared.queries + token * HeadDim + lane * 4;
        float memory[RowsInFlight];
        for (uint r = 0; r < RowsInFlight; ++r) {
          memory[r] = 0.0f;
          for (uint i = 0; i < 4; ++i) {
            state[r][i] *= decay[i];
            memory[r] += state[r][i] * float(key[i]);
          }
          memory[r] = simd_sum(memory[r]);
        }
        for (uint r = 0; r < RowsInFlight; ++r) {
          const float delta =
              (float(shared.values[value_dim[r] * Rows + token]) -
               memory[r]) *
              b;
          result[r] = 0.0f;
          for (uint i = 0; i < 4; ++i) {
            state[r][i] += float(key[i]) * delta;
            result[r] += state[r][i] * float(query[i]);
          }
          result[r] = simd_sum(result[r]);
        }
      }
      if (lane == 0) {
        for (uint r = 0; r < RowsInFlight; ++r)
          shared.rows[token * HeadDim + value_dim[r]] = bfloat(result[r]);
      }
    }
    for (uint r = 0; r < RowsInFlight; ++r)
      for (uint i = 0; i < 4; ++i)
        state[r][i] = upcoming[r][i];
  }
}

// Whether the block's `rows` rows are a chain, as the GDN's.
template <uint HeadDim, uint Rows>
inline bool kda_decode_chain(threadgroup const KdaDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane) {
  return simd_all(lane >= rows || shared.paths[lane] == (2u << lane) - 1u);
}

// A tree row's output from the state before the block's rows, the GDN's
// transform with the decay gate per channel: S_j = D_j S_j-1 (I - b_j k_j
// k_j^T) + b_j v_j k_j^T with D_j the diagonal of the row's decay, so the
// query transforms as z_j-1 = D_j (z_j - c_j k_j), channel by channel.
template <uint HeadDim, uint Rows>
inline void kda_decode_transform(threadgroup KdaDecodeShared<HeadDim, Rows> &shared, uint rows, uint lane,
                                 uint simd_group) {
  constexpr uint Passes = KdaDecodeShared<HeadDim, Rows>::Passes;
  float z[Passes][4], coefficient[Passes];
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    coefficient[pass] = 0.0f;
    if (token >= rows)
      continue;
    const uint path = shared.paths[token];
    threadgroup const bfloat *query = shared.queries + token * HeadDim + lane * 4;
    for (uint i = 0; i < 4; ++i)
      z[pass][i] = float(query[i]);
    for (uint up = path; up;) {
      const uint row = 31 - clz(up);
      up &= ~(1u << row);
      threadgroup const bfloat *key = shared.keys + row * HeadDim + lane * 4;
      threadgroup const float *decay = shared.decay + row * HeadDim + lane * 4;
      float product = 0.0f;
      for (uint i = 0; i < 4; ++i)
        product += float(key[i]) * z[pass][i];
      const float c = float(shared.beta[row]) * simd_sum(product);
      for (uint i = 0; i < 4; ++i)
        z[pass][i] = decay[i] * (z[pass][i] - c * float(key[i]));
      if (lane == row)
        coefficient[pass] = c;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *transformed = reinterpret_cast<threadgroup float *>(shared.queries);
  static_assert(sizeof(shared.queries) + sizeof(shared.keys) == Rows * HeadDim * sizeof(float),
                "the transformed queries take the q/k rows' place");
  for (uint pass = 0; pass < Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    if (token >= rows)
      continue;
    for (uint i = 0; i < 4; ++i)
      transformed[token * HeadDim + lane * 4 + i] = z[pass][i];
    if (lane < Rows)
      shared.coefficients[token * Rows + lane] = coefficient[pass];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Gated RMSNorm of one row's recurrent output for this value head, one
// simdgroup per row with dimensions 32g + lane, the GDN's gate unchanged
// (it reads only the rows, the packed z and the norm weights): GLM's F32
// norm weights and the sigmoid output gate.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, class W>
inline void kda_decode_gate(threadgroup KdaDecodeShared<HeadDim, Rows> &shared,
                            device const bfloat *packed,
                            device const W *norm_weight, device bfloat *hidden,
                            bool tiled, bool sigmoid_gate, uint value_head, uint lane,
                            uint token) {
#pragma clang fp reassociate(off)
  constexpr uint Groups = HeadDim / 32;
  constexpr uint ZOffset = ConvDim;
  const ulong row = ulong(token) * ValueHeads;
  const ulong hidden_base =
      (row + gdn_output_head<KeyHeads, ValueHeads>(value_head, tiled)) *
      HeadDim;
  bfloat gate[Groups];
  W weight[Groups];
  float value[Groups];
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    gate[g] = packed[token * PackedWidth + ZOffset + value_head * HeadDim + dim];
    weight[g] = norm_weight[dim];
    value[g] = float(shared.rows[token * HeadDim + dim]);
  }
  float total = 0.0f;
  for (uint g = 0; g < Groups; ++g)
    total += simd_sum(value[g] * value[g]);
  const float inverse = rsqrt(total / HeadDim + kRmsEpsilon);
  for (uint g = 0; g < Groups; ++g) {
    const uint dim = 32 * g + lane;
    const bfloat normalized = bfloat((value[g] * inverse) * float(weight[g]));
    const float z = float(gate[g]);
    const bfloat gated = bfloat((float(normalized) * (sigmoid_gate ? 1.0f : z)) /
                                (1.0f + fast::exp2(-1.44269504089f * z)));
    hidden[hidden_base + dim] = gated;
    shared.rows[token * HeadDim + dim] = gated;
  }
}

// Grid {value heads, lanes}, the GDN's batch phase over the KDA operands.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint PackedWidth, uint Rows, uint RowsInFlight, class Table, class W, class State>
inline void kda_decode_batch_phase(
    device const bfloat *packed, device const bfloat *conv_weights,
    device const uchar *current0, device const uchar *current1,
    device const uchar *current2, device const uchar *current3,
    device const uchar *current4, device const uchar *current5,
    device const uchar *current6, device const uchar *current7,
    device uchar *next0, device uchar *next1, device uchar *next2,
    device uchar *next3, device uchar *next4, device uchar *next5,
    device uchar *next6, device uchar *next7, device uchar *tape, device const float *a_scale,
    device const float *dt_bias,
    device const W *gdn_norm_weight, device bfloat *gdn_hidden,
    device const SplashTreeRow *tree,
    device const SplashLaneRows *lane_rows, constant KdaDecodeBatchParams &params,
    uint2 group, uint lane, uint simd_group,
    threadgroup KdaDecodeShared<HeadDim, Rows> &shared,
    device bfloat *table, device float *sums) {
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  uint batch = group.y;
  device const uchar *current = SPLASH_LANE_BINDING(batch, current0, current1, current2, current3, current4, current5, current6, current7);
  device uchar *next = SPLASH_LANE_BINDING(batch, next0, next1, next2, next3, next4, next5, next6, next7);
  // The lane's block of the step's rows.
  const uint first_row = lane_rows[batch].first;
  const uint rows = lane_rows[batch].rows;
  packed += ulong(first_row) * PackedWidth;
  tree += first_row;
  device const bfloat *conv_state_in =
      reinterpret_cast<device const bfloat *>(
          current + ulong(params.batch.layer) * params.batch.conv_layer_bytes);
  device bfloat *conv_state_out = reinterpret_cast<device bfloat *>(
      next + ulong(params.batch.layer) * params.batch.conv_layer_bytes);
  device const State *state_in = reinterpret_cast<device const State *>(
      current + params.batch.convolution_state_bytes +
      ulong(params.batch.layer) * params.batch.recurrent_layer_bytes);
  device State *state_out = reinterpret_cast<device State *>(
      next + params.batch.convolution_state_bytes +
      ulong(params.batch.layer) * params.batch.recurrent_layer_bytes);

  const uint pending_path = params.batch.pending_path[batch];
  const uint pending = popcount(pending_path);
  const KdaTape pending_tape =
      kda_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.batch.pending_tape[batch]);
  const KdaTape step_tape =
      kda_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(tape, params.batch.step_tape[batch]);
  const GdnConvHistory history =
      gdn_conv_history(conv_state_in, pending_tape.inputs, ConvDim, ConvDim, pending, pending_path);

  device bfloat *lane_hidden = gdn_hidden + ulong(first_row) * ValueWidth;
  kda_decode_prologue<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
      packed, conv_weights, history, pending_path, conv_state_out, pending_tape, step_tape, tree,
      rows, a_scale, dt_bias, params.lower_bound, shared, group.x, lane, simd_group);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (kda_decode_chain(shared, rows, lane)) {
    kda_decode_scan<HeadDim, Rows, RowsInFlight, false, State>(state_in, state_out, shared, pending, rows,
                                                               group.x, lane, simd_group);
  } else {
    kda_decode_transform<HeadDim, Rows>(shared, rows, lane, simd_group);
    kda_decode_scan<HeadDim, Rows, RowsInFlight, true, State>(state_in, state_out, shared, pending, rows,
                                                              group.x, lane, simd_group);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // The gate and the table need no barrier past here: a simdgroup's rows
  // past the block's are done.
  const bool tiled = (params.batch.flags & GDN_TILED_HEADS) != 0;
  for (uint pass = 0; pass < KdaDecodeShared<HeadDim, Rows>::Passes; ++pass) {
    const uint token = simd_group + pass * kDecodeSimdgroups;
    if (token >= rows)
      return;
    kda_decode_gate<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows>(
        shared, packed, gdn_norm_weight, lane_hidden, tiled,
        (params.batch.flags & GDN_SIGMOID_GATE) != 0, group.x, lane, token);
    if (table) {
      // Each group owns this head for the block's rows; each simdgroup
      // writes the table of the row it just gated, as the GDN's.
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint head = gdn_output_head<KeyHeads, ValueHeads>(group.x, tiled);
      const uint row = first_row + token;
      const uint tile = row / gguf_sg::kRows;
      for (uint g = 0; g < HeadDim / 64; ++g) {
        const uint column = head * HeadDim + g * 64 + 2 * lane;
        const uint local = token * HeadDim + g * 64 + 2 * lane;
        Table::write(table + ulong(tile) * ValueWidth * gguf_sg::kRows,
                     sums + ulong(tile) * Table::sums_per_tile(ValueWidth), ValueWidth,
                     column / 64, row % gguf_sg::kRows, lane, shared.rows[local], shared.rows[local + 1]);
      }
    }
  }
}

// A lane's state after the first `rows` rows of the path it accepted of its
// step, the GDN's fold over the KDA tape, whose decay rows are per channel.
// Grid {value heads, layers}.
template <uint KeyHeads, uint ValueHeads, uint HeadDim, uint ConvDim,
          uint RowsInFlight, class State, bool Exact = false>
inline void kda_fold_phase(device const uchar *state, device uchar *fold,
                           device uchar *tape, device const uint *retained_rows,
                           constant GDNFoldParams &params, uint2 group,
                           uint lane, uint simd_group,
                           threadgroup KdaPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> &pending) {
  constexpr uint HeadsPerKey = ValueHeads / KeyHeads;
  constexpr uint KeyWidth = KeyHeads * HeadDim;
  constexpr uint ValueWidth = ValueHeads * HeadDim;
  constexpr uint KvWidth = KeyWidth + ValueWidth;
  constexpr uint Batches = HeadDim / kDecodeSimdgroups;
  const uint rows = params.rows, path = retained_rows[0];
  if (uint(popcount(path)) < rows)
    return;
  const uint value_head = group.x, layer = group.y;
  const KdaTape step = kda_tape<KeyHeads, ValueHeads, HeadDim, ConvDim>(
      tape, params.step_tape +
                ulong(layer) * kda_tape_layer_bytes(ConvDim, KvWidth, ValueWidth, ValueHeads));
  for (uint token = simd_group; token < rows; token += kDecodeSimdgroups)
    kda_load_pending<KeyHeads, ValueHeads, HeadDim, SPLASH_TARGET_VERIFY_ROWS>(
        step, pending, token, splash_path_row(path, token), value_head, lane);
  // The head's v channels, and its key head's q and k channels from the first
  // of the key head's value heads.
  if (simd_group < SPLASH_GDN_CONVOLUTION_TAPS - 1) {
    const GdnConvHistory history = gdn_conv_history(
        reinterpret_cast<device const bfloat *>(state + ulong(layer) * params.conv_layer_bytes), step.inputs,
        ConvDim, ConvDim, rows, path);
    device bfloat *carried =
        reinterpret_cast<device bfloat *>(fold + ulong(layer) * params.conv_layer_bytes) +
        simd_group * ConvDim;
    const uint q_channel = value_head / HeadsPerKey * HeadDim + lane;
    const uint v_channel = 2 * KeyWidth + value_head * HeadDim + lane;
    for (uint g = 0; g < HeadDim / 32; ++g) {
      carried[v_channel + 32 * g] = history.at(simd_group, v_channel + 32 * g);
      if (value_head % HeadsPerKey == 0) {
        carried[q_channel + 32 * g] = history.at(simd_group, q_channel + 32 * g);
        carried[KeyWidth + q_channel + 32 * g] =
            history.at(simd_group, KeyWidth + q_channel + 32 * g);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const State *state_in = reinterpret_cast<device const State *>(
      state + params.convolution_state_bytes + ulong(layer) * params.recurrent_layer_bytes);
  device char *codes = reinterpret_cast<device char *>(fold + params.convolution_state_bytes +
                                                       ulong(layer) * params.codes_layer_bytes);
  device bfloat *scales =
      reinterpret_cast<device bfloat *>(codes + state_codec_scales_offset(ValueHeads * HeadDim, HeadDim));
  const auto base = [&](uint value_dim) {
    return (ulong(value_head) * HeadDim + value_dim) * HeadDim + lane * 4;
  };
  for (uint batch = 0; batch < Batches; batch += RowsInFlight) {
    uint value_dim[RowsInFlight];
    float values[RowsInFlight][4];
    for (uint r = 0; r < RowsInFlight; ++r) {
      value_dim[r] = (batch + r) * kDecodeSimdgroups + simd_group;
      for (uint i = 0; i < 4; ++i)
        values[r][i] = float(state_in[base(value_dim[r]) + i]);
    }
    kda_fold_rows<HeadDim, SPLASH_TARGET_VERIFY_ROWS, RowsInFlight>(values, pending, rows, value_dim, lane);
    for (uint r = 0; r < RowsInFlight; ++r)
      if (Exact)
        *reinterpret_cast<device vec<State, 4> *>(reinterpret_cast<device State *>(codes) + base(value_dim[r])) =
            vec<State, 4>(float4(values[r][0], values[r][1], values[r][2], values[r][3]));
      else
        state_code_quad<State>(values[r], codes + base(value_dim[r]),
                               scales + base(value_dim[r]) / SPLASH_STATE_CODEC_BLOCK, lane);
  }
}

// W: the norm weights' stored type. GLM's GGUFs hold them F32, so the KDA
// entries are the _f32 ones alone. Gate carries the layers' lower bound
// (metal/abi/GlmKda.h); dt_bias is F32 per channel where the GDN's is bf16
// per head.
#define KDA_DECODE_BUFFERS(W) \
    device const bfloat *packed [[buffer(0)]], \
    device const bfloat *conv_weights [[buffer(1)]], \
    device const uchar *current0 [[buffer(2)]], device const uchar *current1 [[buffer(3)]], \
    device const uchar *current2 [[buffer(4)]], device const uchar *current3 [[buffer(5)]], device const uchar *current4 [[buffer(6)]], device const uchar *current5 [[buffer(7)]], device const uchar *current6 [[buffer(8)]], device const uchar *current7 [[buffer(9)]], \
    device uchar *next0 [[buffer(10)]], device uchar *next1 [[buffer(11)]], \
    device uchar *next2 [[buffer(12)]], device uchar *next3 [[buffer(13)]], device uchar *next4 [[buffer(14)]], device uchar *next5 [[buffer(15)]], device uchar *next6 [[buffer(16)]], device uchar *next7 [[buffer(17)]], \
    device uchar *tape [[buffer(18)]], device const float *a_scale [[buffer(19)]], \
    device const float *dt_bias [[buffer(20)]], device const W *gdn_norm_weight [[buffer(21)]], \
    device bfloat *gdn_hidden [[buffer(22)]], device const SplashTreeRow *tree [[buffer(23)]], \
    device const SplashLaneRows *lane_rows [[buffer(24)]]
#define KDA_DECODE_THREADS \
    uint2 group [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]
#define KDA_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State) \
    threadgroup KdaDecodeShared<HeadDim, Rows> shared; \
    kda_decode_batch_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, 2, Layout, W, State>( \
        packed, conv_weights, current0, current1, current2, current3, current4, current5, current6, current7, next0, \
        next1, next2, next3, next4, next5, next6, next7, tape, a_scale, dt_bias, \
        gdn_norm_weight, gdn_hidden, tree, lane_rows, params, group, lane, simd_group, shared, \
        table, sums);
// Entries without a table pass null pointers, which skip the write; their Layout only completes the template.
#define KDA_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, W, State) \
  kernel void Name(KDA_DECODE_BUFFERS(W), \
      constant KdaDecodeBatchParams &params [[buffer(25)]], KDA_DECODE_THREADS) { \
    KDA_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, nullptr, nullptr, gguf_sg::Table16, W, \
                    State) \
  }
// The out-projection's table (Layout: gguf_sg::Table16).
#define KDA_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, Layout, W, State) \
  kernel void Name(KDA_DECODE_BUFFERS(W), \
      device bfloat *table [[buffer(25)]], device float *sums [[buffer(26)]], \
      constant KdaDecodeBatchParams &params [[buffer(27)]], KDA_DECODE_THREADS) { \
    KDA_DECODE_BODY(KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Rows, table, sums, Layout, W, State) \
  }
// Each entry over an fp32 state and, as Name_bf16_state, a bf16 one, of the
// narrow rows (SPLASH_GDN_NARROW_ROWS) alone: the per-channel decay gates
// double a block's gates memory, so a 16-row kernel's operands would pass
// Apple silicon's 32 KB of threadgroup memory.
#define KDA_DECODE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, W) \
  KDA_DECODE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, W, float) \
  KDA_DECODE_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, W, \
                    bfloat)
#define KDA_DECODE_TABLE_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, Layout, W) \
  KDA_DECODE_TABLE_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, SPLASH_GDN_NARROW_ROWS, Layout, \
                          W, float) \
  KDA_DECODE_TABLE_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, PackedWidth, \
                          SPLASH_GDN_NARROW_ROWS, Layout, W, bfloat)

// GLM-5.3-Flash (64 key and value heads), whose norms load as F32 from its
// GGUFs.
KDA_DECODE_ENTRY(verify_kda_fused_f32, 64, 64, 128, 24576, 41024, float)
KDA_DECODE_TABLE_ENTRY(verify_kda_fused_table16_f32, 64, 64, 128, 24576, 41024, gguf_sg::Table16, float)

// The fold of a step's rows alone (Kda::addFold), over an fp32 state and, as
// Name_bf16_state, a bf16 one. It reads no packed rows, so shapes of one head
// layout share it.
#define KDA_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, State, Exact) \
  kernel void Name(device const uchar *state [[buffer(0)]], device uchar *fold [[buffer(1)]], \
      device uchar *tape [[buffer(2)]], device const uint *retained_rows [[buffer(3)]], \
      constant GDNFoldParams &params [[buffer(4)]], KDA_DECODE_THREADS) { \
    threadgroup KdaPendingShared<HeadDim, SPLASH_TARGET_VERIFY_ROWS> pending; \
    kda_fold_phase<KeyHeads, ValueHeads, HeadDim, ConvDim, 2, State, Exact>( \
        state, fold, tape, retained_rows, params, group, lane, simd_group, pending); \
  }
#define KDA_FOLD_ENTRY(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, Exact) \
  KDA_FOLD_KERNEL(Name, KeyHeads, ValueHeads, HeadDim, ConvDim, float, Exact) \
  KDA_FOLD_KERNEL(Name##_bf16_state, KeyHeads, ValueHeads, HeadDim, ConvDim, bfloat, Exact)

KDA_FOLD_ENTRY(verify_kda_fold, 64, 64, 128, 24576, false)
// A cached state in the running format (--cached-states exact).
KDA_FOLD_ENTRY(verify_kda_fold_exact, 64, 64, 128, 24576, true)
#undef KDA_FOLD_ENTRY
#undef KDA_FOLD_KERNEL
#undef KDA_DECODE_ENTRY
#undef KDA_DECODE_TABLE_ENTRY
#undef KDA_DECODE_KERNEL
#undef KDA_DECODE_TABLE_KERNEL
#undef KDA_DECODE_BODY
#undef KDA_DECODE_THREADS
#undef KDA_DECODE_BUFFERS
