#pragma once

#include "metal/CommandGraph.hpp"
#include "ops/GDN.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Linear.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

// GLM-5.3-Flash's KDA linear attention (metal/abi/GlmKda.h,
// kernels/prefill/glm_kda.metal, kernels/decode/glm_kda.metal): the GDN
// family's geometry with a decay gate per channel of a value head rather
// than a scalar per head, floored by `lowerBound` (the family's
// kda_gate_lower_bound, -5) before its sigmoid, the L2 norm of q and k
// rather than their RMS norm, and an F32 time bias per channel where the
// GDN's is bf16 per head. The state storage, head order, tape and capture
// contracts are the GDN's (ops/GDN.hpp).
struct KdaShape final {
  uint32_t keyHeads = 0;
  uint32_t valueHeads = 0;
  uint32_t headDimension = 0;
  uint32_t convolutionDimension = 0;
  uint32_t packedWidth = 0;
  // Gates the normalized output by sigmoid(z), as every KDA family does.
  bool sigmoidGate = true;
  // kda_gate_lower_bound: the floor of every channel's decay gate before
  // its sigmoid.
  float lowerBound = 0;

  [[nodiscard]] constexpr bool valid() const noexcept {
    return keyHeads && valueHeads && valueHeads % keyHeads == 0 &&
           headDimension && convolutionDimension && packedWidth &&
           convolutionDimension ==
               (uint64_t{2} * keyHeads + valueHeads) * headDimension &&
           packedWidth >= convolutionDimension +
                              uint64_t{valueHeads} * headDimension +
                              uint64_t{2} * valueHeads &&
           lowerBound < 0;
  }

  bool operator==(const KdaShape &) const = default;
};

struct KdaPrefillBuffers final {
  metal::MetalBuffer packed;
  metal::MetalBuffer convolutionWeights;
  metal::MetalBuffer convolutionIn;
  metal::MetalBuffer convolutionOut;
  metal::MetalBuffer queries;
  metal::MetalBuffer keys;
  metal::MetalBuffer values;
  // The key heads' decay weights (a_scale) fp32.
  metal::MetalBuffer decayWeights;
  // The channels' time bias fp32, valueHeads x headDimension of them.
  metal::MetalBuffer timeBias;
  // The rows' decay gates fp32, tokens x valueHeads x headDimension.
  metal::MetalBuffer decay;
  metal::MetalBuffer beta;
  metal::MetalBuffer recurrentIn;
  metal::MetalBuffer recurrentOut;
  metal::MetalBuffer recurrentRows;
  NormWeights mixerNorm;
  metal::MetalBuffer hidden;
};

struct KdaDecodeBuffers final {
  metal::MetalBuffer packed;
  metal::MetalBuffer convolutionWeights;
  std::span<const metal::MetalBuffer> currentStates;
  std::span<const metal::MetalBuffer> nextStates;
  metal::MetalBuffer tape;
  // Each lane's tape, whose first rows its block's rows are.
  std::span<const GdnTapeLane> tapes;
  // Each lane's block of the step's `rows` rows (SplashLaneRows), at most
  // SPLASH_GDN_NARROW_ROWS of them: the per-channel decay gates double a
  // block's threadgroup memory, so the KDA kernels hold no _r16 variant and
  // a lane's verify rows are split into narrow blocks.
  metal::MetalBuffer laneRows;
  uint32_t rows = 0;
  uint32_t laneCap = 0;
  metal::MetalBuffer decayWeights;
  metal::MetalBuffer timeBias;
  NormWeights mixerNorm;
  metal::MetalBuffer hidden;
  metal::MetalBuffer tree;
  LinearScratch linearScratch{};
};

[[nodiscard]] uint64_t kdaTapeLayerBytes(const KdaShape &shape) noexcept;

class Kda final {
public:
  // The GDN's prefill (GDN::addPrefill) over the KDA operands and kernels.
  static void addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                         KdaPrefillBuffers buffers, KdaShape shape, uint32_t tokens,
                         GdnStateFormat state, GdnHeadOrder order,
                         std::span<const GdnPrefillCapture> captures = {}, bool codes = true);
  // The step of buffers.tapes' lanes, 1 to SPLASH_MAXIMUM_BATCH_WIDTH.
  // Throws when a lane's block or pending path exceeds
  // SPLASH_GDN_NARROW_ROWS rows, which the KDA kernels hold at most.
  static PreparedInput addDecode(metal::CommandGraph &graph, KdaDecodeBuffers buffers,
                                 KdaShape shape, uint32_t layer,
                                 GdnStateStrides state,
                                 GdnHeadOrder order,
                                 LinearInput input);
  // The GDN's fold (GDN::addFold) over the KDA tape, whose decay rows are
  // per channel.
  static void addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, KdaShape shape,
                      uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                      bool codes = true);
};

} // namespace splash::ops
