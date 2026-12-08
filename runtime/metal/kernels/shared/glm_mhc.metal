#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/activation.h"
#include "metal/kernels/common/rms_inverse.h"

// GLM-5.3-Flash's mHC hyper-connections (metal/abi/GlmMhc.h, ops/GlmMhc.cpp):
// a residual of 4 streams of 4096 fp32 values per row. Before every mixer and
// FFN a mix RMS-normalizes all of a row's stream values (glm_mhc_flatten_
// norm), a projection takes them to 24 coefficients, whose gates
// (glm_mhc_gates) are the pre mix (sigmoid, plus the epsilon), the post
// injection (sigmoid, doubled) and the 4x4 combine matrix normalized by the
// family's Sinkhorn iterations; the row's branch input is its streams
// averaged by the pre mix. After the branch, glm_mhc_post writes every
// stream back: the branch's output scaled by its stream's post weight, plus
// every source stream scaled by the combine matrix.
//
// glm_mhc_gates computes the 24 gates redundantly in every thread of the
// row's threadgroup: a 4x4 matrix and twenty normalizations are cheaper than
// staging them, and every thread then reads its own copy for the mixed row
// and the gates stores (threads 0..19 store them).

constant constexpr uint kMhcRowThreads = 256;
constant constexpr uint kMhcGateThreads = 128;

// The RMS norm (no weight, kRmsEpsilon) of all of a row's stream values, the
// projection's input, bf16 (the float projection's input rows). One
// threadgroup per row.
kernel void glm_mhc_flatten_norm(device const float *streams [[buffer(0)]],
                                 device bfloat *flat [[buffer(1)]],
                                 constant GlmMhcFlatParams &p [[buffer(2)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
  const uint width = p.streams * p.hidden;
  const ulong base = ulong(row) * width;
  float partial = 0.0f;
  for (uint d = tid; d < width; d += kMhcRowThreads)
    partial += streams[base + d] * streams[base + d];
  threadgroup float reductions[kMhcRowThreads / 32];
  reductions[simd_group] = simd_sum(partial);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kMhcRowThreads / 32; ++g)
    total += reductions[g];
  const float inverse = rsqrt(total / float(width) + kRmsEpsilon);
  for (uint d = tid; d < width; d += kMhcRowThreads)
    flat[base + d] = bfloat(streams[base + d] * inverse);
}

// The row's gates and its branch input: mixes is the projection's fp32 row
// of p.mixes values, [pre 4][post 4][combine 16 dst-major], scale its three
// F32 scale factors and base its 24 F32 biases. The combine matrix is
// softmaxed over dst, then epsilon-floored and normalized by p.iterations
// Sinkhorn iterations: one column normalization (per dst, over src), then
// iterations - 1 repetitions of a row normalization (per src, over dst) and
// a column one.
kernel void glm_mhc_gates(device const float *streams [[buffer(0)]],
                          device const float *mixes [[buffer(1)]],
                          device const float *scale [[buffer(2)]],
                          device const float *base [[buffer(3)]],
                          device bfloat *mixed [[buffer(4)]],
                          device float *gates [[buffer(5)]],
                          constant GlmMhcGateParams &p [[buffer(6)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Streams = 4;
  device const float *row_mixes = mixes + ulong(row) * p.mixes;
  float pre[Streams], post[Streams], comb[Streams][Streams];
  for (uint s = 0; s < Streams; ++s) {
    pre[s] = splash_sigmoid(row_mixes[s] * scale[0] + base[s]) + p.epsilon;
    post[s] = 2.0f * splash_sigmoid(row_mixes[Streams + s] * scale[1] + base[Streams + s]);
  }
  for (uint src = 0; src < Streams; ++src) {
    // Softmax over dst of each source's column.
    float m[Streams];
    float highest = -INFINITY;
    for (uint dst = 0; dst < Streams; ++dst) {
      m[dst] = row_mixes[2 * Streams + dst * Streams + src] * scale[2] +
               base[2 * Streams + dst * Streams + src];
      highest = max(highest, m[dst]);
    }
    float sum = 0.0f;
    for (uint dst = 0; dst < Streams; ++dst) {
      m[dst] = fast::exp(m[dst] - highest);
      sum += m[dst];
    }
    // The softmaxed matrix, then epsilon-floored, as the reference does.
    for (uint dst = 0; dst < Streams; ++dst)
      comb[dst][src] = m[dst] / sum + p.epsilon;
  }
  for (uint iteration = 0; iteration < p.iterations; ++iteration) {
    // A column normalization (per dst, over src) ...
    for (uint dst = 0; dst < Streams; ++dst) {
      float sum = p.epsilon;
      for (uint src = 0; src < Streams; ++src)
        sum += comb[dst][src];
      for (uint src = 0; src < Streams; ++src)
        comb[dst][src] /= sum;
    }
    // ... preceded by a row normalization (per src, over dst) on every
    // iteration past the first.
    if (iteration + 1 == p.iterations)
      break;
    for (uint src = 0; src < Streams; ++src) {
      float sum = p.epsilon;
      for (uint dst = 0; dst < Streams; ++dst)
        sum += comb[dst][src];
      for (uint dst = 0; dst < Streams; ++dst)
        comb[dst][src] /= sum;
    }
  }
  // The gates row: [post 4][comb dst-major 16], for glm_mhc_post.
  if (tid < Streams)
    gates[ulong(row) * (Streams + Streams * Streams) + tid] = post[tid];
  else if (tid < Streams + Streams * Streams) {
    const uint index = tid - Streams;
    gates[ulong(row) * (Streams + Streams * Streams) + tid] =
        comb[index / Streams][index % Streams];
  }
  // The streams averaged by the pre mix: the branch's input.
  const ulong stream_base = ulong(row) * Streams * p.hidden;
  for (uint d = tid; d < p.hidden; d += kMhcGateThreads) {
    float sum = 0.0f;
    for (uint s = 0; s < Streams; ++s)
      sum += streams[stream_base + s * p.hidden + d] * pre[s];
    mixed[ulong(row) * p.hidden + d] = bfloat(sum);
  }
}

// Every stream after the branch: its output scaled by the stream's post
// weight, plus every source stream scaled by the combine matrix. A thread
// owns a dimension of every stream, so the streams update in place.
kernel void glm_mhc_post(device float *streams [[buffer(0)]],
                         device const bfloat *branch [[buffer(1)]],
                         device const float *gates [[buffer(2)]],
                         constant GlmMhcPostParams &p [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint Streams = 4;
  const ulong stream_base = ulong(row) * Streams * p.hidden;
  device const float *row_gates = gates + ulong(row) * (Streams + Streams * Streams);
  for (uint d = tid; d < p.hidden; d += kMhcGateThreads) {
    const float out = float(branch[ulong(row) * p.hidden + d]);
    float values[Streams];
    for (uint src = 0; src < Streams; ++src)
      values[src] = streams[stream_base + src * p.hidden + d];
    for (uint dst = 0; dst < Streams; ++dst) {
      float sum = out * row_gates[dst];
      for (uint src = 0; src < Streams; ++src)
        sum += values[src] * row_gates[Streams + dst * Streams + src];
      streams[stream_base + dst * p.hidden + d] = sum;
    }
  }
}
