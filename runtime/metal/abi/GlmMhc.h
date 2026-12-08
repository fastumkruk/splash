#pragma once

// Parameter layouts of GLM-5.3-Flash's mHC hyper-connection kernels
// (kernels/shared/glm_mhc.metal, ops/GlmMhc.cpp): a residual of `streams`
// parallel streams of `hidden` fp32 values per row. Before a mixer or an FFN
// a mix RMS-normalizes all streams' values (flatten_norm), projects them to
// `mixes` coefficients (an ops::Projection float tile of the mix's fn), from
// which the gates kernel takes the pre mix (sigmoid, plus the epsilon), the
// post injection (sigmoid, doubled) and the combine matrix (Sinkhorn-
// normalized), and averages the streams by the pre mix into the block's
// input. After the block the post kernel writes every stream back: the
// block's output scaled by its stream's post weight, plus every source
// stream scaled by the combine matrix.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

// The rows' flatten + RMS norm (glm_mhc_flatten_norm): one threadgroup of
// 256 threads per row, streams x hidden fp32 values in and out.
struct GlmMhcFlatParams {
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
};

// The gates and the pre-mixed input (glm_mhc_gates): one threadgroup of 128
// threads per row. `mixes` coefficient values per row: pre and post of
// `streams` each, then the streams^2 combine coefficients, combine[dst][src]
// at 8 + dst * streams + src.
struct GlmMhcGateParams {
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
  uint32_t mixes;
  // Added to the pre gates after their sigmoid and to every Sinkhorn sum.
  float epsilon;
  // Sinkhorn iterations: one column normalization, then iterations - 1
  // repetitions of a row and a column normalization.
  uint32_t iterations;
};

static_assert(sizeof(GlmMhcGateParams) == 24,
              "mHC gate parameters are 24 bytes on both sides");

// The post combine (glm_mhc_post): one threadgroup of 128 threads per row,
// the gates row of 4 + streams^2 fp32 values glm_mhc_gates wrote (post at 0,
// combine[dst][src] at 4 + dst * streams + src).
struct GlmMhcPostParams {
  uint32_t rows;
  uint32_t streams;
  uint32_t hidden;
};
