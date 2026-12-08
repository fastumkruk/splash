#pragma once

#include "metal/CommandGraph.hpp"

#include <cstdint>

namespace splash::ops {

// GLM-5.3-Flash's mHC hyper-connections (metal/abi/GlmMhc.h,
// kernels/shared/glm_mhc.metal): a residual of `streams` streams of `hidden`
// fp32 values per row. Before a mixer or an FFN a mix RMS-normalizes all of
// a row's stream values (addFlatten), which a Projection float tile of the
// mix's fn takes to `mixes` coefficients, whose gates addGates computes
// alongside the pre-mixed branch input; after the branch addPost writes
// every stream back.
struct GlmMhcShape final {
  uint32_t streams = 0;
  uint32_t hidden = 0;
  uint32_t mixes = 0;
  // Added to the pre gates after their sigmoid and to every Sinkhorn sum.
  float epsilon = 0;
  uint32_t iterations = 0;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return streams == 4 && hidden && mixes == (2 + streams) * streams &&
           epsilon > 0 && iterations;
  }

  bool operator==(const GlmMhcShape &) const = default;
};

struct GlmMhcGateBuffers final {
  metal::MetalBuffer streams;
  // The fn projection's fp32 rows of shape.mixes values (its float tile).
  metal::MetalBuffer mixes;
  // The mix's three F32 scale factors and 24 F32 biases.
  metal::MetalBuffer scale;
  metal::MetalBuffer base;
  // The branch input: the streams averaged by the pre mix (bf16).
  metal::MetalBuffer mixed;
  // The rows' gates for addPost: post[streams], then the combine matrix
  // dst-major, streams + streams^2 fp32 values per row.
  metal::MetalBuffer gates;
};

class GlmMhc final {
public:
  // The RMS norm (no weight) of all of a row's stream values, the fn
  // projection's input: streams x hidden fp32 values in, bf16 out (the float
  // projection's input rows).
  static void addFlatten(metal::CommandGraph &graph, metal::MetalBuffer streams,
                         metal::MetalBuffer flat, GlmMhcShape shape, uint32_t rows);
  // The rows' gates from the fn projection's rows and the pre-mixed branch
  // input (bf16 rows of shape.hidden).
  static void addGates(metal::CommandGraph &graph, GlmMhcGateBuffers buffers,
                       GlmMhcShape shape, uint32_t rows);
  // Every stream after the branch: its bf16 output scaled by the stream's
  // post weight, plus every source stream scaled by the combine matrix of
  // buffers.gates, in place.
  static void addPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                      metal::MetalBuffer branch, metal::MetalBuffer gates,
                      GlmMhcShape shape, uint32_t rows);
};

} // namespace splash::ops
