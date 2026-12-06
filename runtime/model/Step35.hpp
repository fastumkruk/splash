#pragma once

// Step-3.7-Flash (StepFun; GGUF architecture step35, model type step35): a
// pre-norm decoder of the Qwen MoE's blocks whose 45 layers all attend, as a
// layout of the Qwen hybrid's with no GDN layers (QwenHybridLayout). What it
// changes are values of the blocks the Qwen targets share:
//  - Attention of two kinds in turn: every fourth layer (0, 4, ..., 44) reads
//    every key with 64 query heads, RoPE over 32 of each head's 64 pairs of a
//    base of 5e6 whose inverse frequencies the model's rope_freqs scale pair
//    by pair (kStep35RopeFactors); the other 33 layers read the 512 keys that
//    end at their row with 96 query heads and RoPE over whole heads of a base
//    of 1e4. Every layer's q projection holds each query head's output gate
//    after its queries (attentionGate); a GGUF stores one gate row per head,
//    which its image replicates over the head's rows (GgufImage.cpp
//    Step35Gguf).
//  - Plain RMS norms (x * rsqrt(mean(x^2) + eps) * w), as a GGUF stores them.
//    The GGUF's epsilon is 1e-5; splash's kernels hold the global 1e-6
//    (SPLASH_RMS_EPSILON), a documented deviation of this family.
//  - Its first three layers' FFN is a dense SwiGLU; the others' a MoE that
//    ranks its experts by their sigmoid score plus a learned bias per expert,
//    weights its top 8 of 288 by the scores over the sum of theirs, scaled by
//    3, beside an ungated shared expert as wide as a routed one. (The GGUF's
//    last two layers clamp their experts' SwiGLU, swiglu_clamp_exp/shexp;
//    splash's MoE blocks do not clamp, a documented deviation.)
//  - One token ends a turn (<|im_end|>), and no mask token is its own: a
//    DFlash2 draft chooses one of its reserved [PAD...] tokens.
// Its target is the Qwen3.5 architecture's (model/QwenTarget.cpp) over its
// layers: every layer attends and none keeps GDN state. Its weights load from
// a GGUF alone; no safetensors checkpoint of it is served.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

namespace splash::model {

// Step-3.7-Flash's sliding-window layers, a bit per layer (every layer
// attends): all but every fourth from layer 0 (0, 4, ..., 44), which attend
// every key.
inline constexpr uint64_t kStep35SlidingLayers = [] {
  uint64_t layers = 0;
  for (uint32_t layer = 0; layer < 45; ++layer)
    if (layer % 4 != 0) layers |= uint64_t{1} << layer;
  return layers;
}();

// The pair-by-pair divisors of the full-attention layers' RoPE inverse
// frequencies, as the GGUF's rope_freqs.weight holds them (64 values; the
// full layers rotate 32 pairs and read the first 32). Held in the layout so
// that loading a GGUF checks its rope_freqs against them (Step35.cpp).
inline constexpr std::array<float, 64> kStep35RopeFactors = [] {
  std::array<float, 64> factors{};
  factors.fill(1.0F);
  factors[14] = 1.1383628845214844F;
  factors[15] = 1.3744993209838867F;
  factors[16] = 1.5764362812042236F;
  factors[17] = 1.7337294816970825F;
  factors[18] = 1.8475685119628906F;
  factors[19] = 1.9256492853164673F;
  factors[20] = 1.9772508144378662F;
  for (uint32_t pair = 21; pair < 32; ++pair) factors[pair] = 2.0F;
  return factors;
}();

struct Step35Layout final : QwenHybridLayout {
  // Its config's model type, whose keys its config.json holds at its top
  // level, and its GGUFs' architecture. No safetensors checkpoint loads.
  static constexpr std::string_view modelType = "step35";
  static constexpr bool flatConfig = true;
  static constexpr std::string_view ggufArchitecture = "step35";

  // Step-3.7-Flash's, its one family (kFamilies). Its context is the native
  // one: YaRN does not serve it (its two RoPE bases would stretch apart).
  constexpr Step35Layout()
      : QwenHybridLayout{{.nativeContextTokens = 262'144,
                          .layers = 45,
                          .hiddenSize = 4096,
                          .vocabularySize = 128'896,
                          .packedFullWidth = 26'624,
                          .attentionWidth = 12'288,
                          .attentionQueryHeads = 96,
                          .attentionKvHeads = 8,
                          .attentionHeadDimension = 128,
                          .attentionGate = true,
                          .attentionSinks = false,
                          .float32NormsOnly = true,
                          .attentionNormMean = 1.470F,
                          .rotaryPairs = 64,
                          .rotaryTheta = 10'000.0F,
                          .fullAttentionQueryHeads = 64,
                          .fullRotaryPairs = 32,
                          .fullRotaryTheta = 5'000'000.0F,
                          .fullRotaryFactors = kStep35RopeFactors,
                          .slidingWindow = 512,
                          .slidingLayers = kStep35SlidingLayers,
                          .unrotatedLayers = 0,
                          .fullAttentionPeriod = 1,
                          .firstDraftMaskToken = 128'815,
                          .lastDraftMaskToken = 128'895,
                          .stopTokens = {128'007},
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 11'264,
                          .experts = 288,
                          .expertsPerToken = 8,
                          .expertIntermediateSize = 1'280,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 1,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = 3.0F,
                          .leadingDenseLayers = 3},
                         "Step-3.7-Flash"} {}
  bool operator==(const Step35Layout &) const = default;
};

// A leading layer's dense SwiGLU.
struct Step35DenseFfnWeights final {
  ops::Projection gate;
  ops::Projection up;
  ops::Projection down;

  [[nodiscard]] ops::SwiGluProjections projections() const noexcept { return {&gate, &up, &down}; }
};

// A layer: its mixer, an attention with its output gate, the norms before it
// and before the FFN, and the FFN, dense on the leading layers and a MoE block
// on the others (QwenTargetDimensions::isMoeLayer).
struct Step35LayerWeights final {
  ops::NormWeights inputNorm;
  QwenMixerWeights mixer;
  ops::NormWeights postAttentionNorm;
  std::variant<Step35DenseFfnWeights, ops::BlockMoeWeights> ffn;
};

using Step35Weights = QwenTargetWeights<Step35Layout, Step35LayerWeights>;

[[nodiscard]] Step35Weights loadStep35Weights(metal::MetalBackend &backend, Step35Layout layout,
                                              const QwenTargetFiles &files);

// A layer's FFN: its MoE block, null for a leading layer's, and a leading
// layer's dense SwiGLU, empty for the others.
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Step35LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Step35LayerWeights &layer) noexcept;

} // namespace splash::model
