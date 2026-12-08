#pragma once

// GLM-5.3-Flash (zai-org/GLM-5.3-Flash; GGUF architecture glm5-next, text
// model type glm5_next_text): the Qwen hybrid's blocks over 45 layers, every
// fourth layer (3, 7, ..., 43) a DSA attention layer and the others a KDA
// linear-attention layer, with four additions of its own.
//  - MLA attention without RoPE (qk_rope_head_dim is zero): a DSA layer's q
//    comes of a LoRA (hidden to qLoraRank, a norm, to attentionWidth), and its
//    K and V of the kvLoraRank-wide latent both compress to, which its KV
//    pages hold (one physical head of that width: attentionKvHeads and
//    attentionHeadDimension); per logical head they expand to
//    qkNopeHeadDimension keys and vHeadDimension values through per-head
//    projections. Its DSA indexer scores the pooled keys of blocks of
//    indexerBlockTokens tokens and a row attends the indexerTopBlocks blocks
//    it scores highest, as the Qwen4 architecture's QSA indexer.
//  - KDA linear attention: q, k and v projections of gdnValueHeads heads of
//    gdnHeadDimension each, a short convolution of the same three as separate
//    tensors, low-rank forget and output gates floored at kdaGateLowerBound
//    before their sigmoids, and the delta rule's per-head decay and beta.
//  - mHC hyper-connections: the residual is hyperConnections streams, and in
//    place of every norm before a mixer or an FFN a mix projects all streams
//    to mhcMixDimension coefficients, added to their base and normalized by
//    hyperSinkhornIterations Sinkhorn iterations with learned scales.
//  - Its checkpoints' RMS norms take rmsNormEpsilon 1e-5 where the kernels
//    take 1e-6 (rms_inverse.h kRmsEpsilon); the difference moves a row by less
//    than bf16 rounds it to. Its LayerNorms (the DSA indexer's k norm, with
//    bias) take 1e-6 as the kernels do.
// Its MoE selects its top experts by score plus a per-expert bias, a sigmoid
// router with an ungated shared expert of one routed expert's width, the
// experts' SwiGLU softcapped at 10. Its weights load from a GGUF alone: no
// safetensors checkpoint of GLM-5.3-Flash is served, so its
// safetensorsTargetPlan refuses.

#include "QwenHybridLayout.hpp"
#include "QwenTarget.hpp"
#include "QwenTargetFiles.hpp"
#include "metal/abi/GlmDsa.h"
#include "ops/Linear.hpp"
#include "ops/MoE.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <variant>

namespace splash::model {

struct GgufTargetPlan;
struct SafetensorsTargetPlan;

struct Glm5NextLayout final : QwenHybridLayout {
  // Its config's text model type and its GGUFs' architecture.
  static constexpr std::string_view modelType = "glm5_next_text";
  static constexpr std::string_view ggufArchitecture = "glm5-next";

  // GLM-5.3-Flash's, its first family (kFamilies). Its context is the native
  // one, the runtime's KV ceiling: its attention takes no RoPE to stretch.
  constexpr Glm5NextLayout()
      : QwenHybridLayout{{.nativeContextTokens = 1'048'576,
                          .yarnContextTokens = 0,
                          .layers = 45,
                          .hiddenSize = 4096,
                          .vocabularySize = 154880,
                          // q k v 8192 | z 8192 | beta 64 | f 8192.
                          .packedGdnWidth = 41024,
                          // q_a 1536 | kv_a 512 | indexer k 128 | indexer proj 32 | compressor gate 128.
                          .packedFullWidth = 2336,
                          .convolutionDimension = 24576,
                          .gdnKeyHeads = 64,
                          .gdnValueHeads = 64,
                          .gdnHeadDimension = 128,
                          .gdnSigmoidGate = true,
                          .attentionWidth = 16384,
                          .attentionQueryHeads = 64,
                          .attentionKvHeads = 1,
                          .attentionHeadDimension = 512,
                          .attentionGate = false,
                          .attentionSinks = false,
                          .float32NormsOnly = true,
                          // Measured on the released GGUF's attn_norm of the
                          // 11 DSA layers (blk.3 to blk.43), 0.021 to 0.047.
                          .attentionNormMean = 0.0325F,
                          .rmsNormEpsilon = 1e-5F,
                          .rotaryPairs = 0,
                          .rotaryTheta = 0.0F,
                          .unrotatedLayers = (uint64_t{1} << 11) - 1,
                          .fullAttentionPeriod = 4,
                          // Its reserved [PAD154856] token, which
                          // incoai/GLM-5.3-Flash-DFlash2's dflash_config names.
                          .maskToken = 154856,
                          .stopTokens = {154820, 154827, 154829},
                          .draftVocabulary = {},
                          .draftReadsLayerInputs = false,
                          .draftEmbeddingNorm = false,
                          .draftReadsNextMix = false,
                          .ffnKind = QwenFfnKind::SparseMoe,
                          .intermediateSize = 12288,
                          .experts = 288,
                          .expertsPerToken = 8,
                          .expertIntermediateSize = 2048,
                          .moeRouter = ops::MoeRouter::SigmoidNormalized,
                          .sharedExpertSlices = 1,
                          .sharedExpertGate = false,
                          .expertSelectionBias = true,
                          .expertRoutedScale = 2.5F,
                          .expertGateSoftcap = 10,
                          .expertUpSoftcap = 10,
                          .leadingDenseLayers = 3,
                          .hyperConnections = 4,
                          .hyperRank = 0,
                          .indexerHeads = 32,
                          .indexerHeadDimension = 128,
                          .indexerTopBlocks = 512,
                          .indexerBlockTokens = 4,
                          .mlaHeads = 64,
                          .qLoraRank = 1536,
                          .kvLoraRank = 512,
                          .qkNopeHeadDimension = 256,
                          .vHeadDimension = 256,
                          .kdaGateLowerBound = -5.0F,
                          .mhcMixDimension = 24,
                          .hyperSinkhornIterations = 20},
                         "GLM-5.3-Flash"} {}
  bool operator==(const Glm5NextLayout &) const = default;

  // The KV pages of its DSA layers' MLA latent: one head of kvLoraRank values
  // (attentionKvHeads, attentionHeadDimension), each page also holding its
  // blocks' pooled indexer keys; the attention reads the blocks its indexer
  // selects, in the value order that reader takes.
  [[nodiscard]] constexpr kv::Layout kvLayout() const noexcept {
    return {.attentionLayers = attentionLayerCount(),
            .kvHeads = attentionKvHeads,
            .headDimension = attentionHeadDimension,
            .indexDimension = indexerHeadDimension,
            .valuesTokenMajor = kv::valuesTokenMajorFor(kv::Reads::SelectedBlocks),
            .reads = kv::Reads::SelectedBlocks};
  }
  // The GDN layers' state and, after it in a cell, the DSA pending keys and
  // their compressor gates (GLM_DSA_PENDING_BYTES a layer, metal/abi/GlmDsa.h:
  // the keys bf16, the gates fp32 after them), in place of the QSA indexer's
  // pending keys.
  [[nodiscard]] constexpr GdnStateLayout gdnStateLayout() const noexcept {
    GdnStateLayout base = QwenHybridLayout::gdnStateLayout();
    base.auxiliaryBytes = uint64_t{attentionLayerCount()} * GLM_DSA_PENDING_BYTES;
    return base;
  }
};

// One mHC mix of the streamWidth() values of the streams: its projection of
// them to the mix coefficients (mhcMixDimension rows), the coefficients' F32
// base and the F32 scales of the mix's three coefficient kinds (the kernels
// normalize them by the layout's Sinkhorn iterations).
struct Glm5MhcWeights final {
  ops::Projection fn;
  metal::MetalBuffer base;
  metal::MetalBuffer scale;
};

// A KDA layer's mixer: its q, k and v projections; their three short
// convolutions, gathered in packed q|k|v order as the GDN's one convolution
// tensor holds them; the forget and output gates' low-rank projections; beta;
// the delta rule's per-head decay (ssm_a) and per-channel time bias
// (ssm_dt.bias); the gated norm of a value head's width; and the output
// projection.
struct Glm5KdaWeights final {
  ops::Projection queries;
  ops::Projection keys;
  ops::Projection values;
  metal::MetalBuffer convolution;
  ops::Projection forgetDown;
  ops::Projection forgetUp;
  ops::Projection gateDown;
  ops::Projection gateUp;
  ops::Projection beta;
  metal::MetalBuffer decay;
  metal::MetalBuffer timeBias;
  ops::NormWeights mixerNorm;
  ops::Projection outputProjection;
};

// A DSA layer's indexer: its key projection and the LayerNorm over a pooled
// key (with bias), its query projection of the q LoRA, its per-head score
// projection (F32), and its k-pool compressor's gate and positional encoding.
struct Glm5IndexerWeights final {
  ops::Projection key;
  ops::NormWeights keyNorm;
  metal::MetalBuffer keyNormBias;
  ops::Projection query;
  ops::Projection scores;
  ops::Projection compressorGate;
  metal::MetalBuffer compressorEncoding;
};

// A DSA layer's attention: the q LoRA (down, its norm, up), the latent KV
// projection and its norm, the per-head K and V expansions of the latent
// (attn_k_b [kv_lora_rank][qk_nope_head_dim][heads] and attn_v_b
// [v_head_dim][kv_lora_rank][heads] as the GGUF stores them, [rows, columns]),
// the output projection, and the DSA indexer.
struct Glm5DsaWeights final {
  ops::Projection queryDown;
  ops::NormWeights queryDownNorm;
  ops::Projection queryUp;
  ops::Projection kvLatent;
  ops::NormWeights kvLatentNorm;
  ops::Projection keysExpand;
  ops::Projection valuesExpand;
  ops::Projection outputProjection;
  Glm5IndexerWeights indexer;
};

using Glm5MixerWeights = std::variant<Glm5KdaWeights, Glm5DsaWeights>;

// A leading layer's dense SwiGLU.
struct Glm5DenseFfnWeights final {
  ops::Projection gate;
  ops::Projection up;
  ops::Projection down;

  [[nodiscard]] ops::SwiGluProjections projections() const noexcept { return {&gate, &up, &down}; }
};

// A layer: the mHC mix before its mixer and the norm of the mix's row
// (attn_norm), the mixer (KDA or DSA), the mHC mix before its FFN and its
// norm (ffn_norm), and the FFN, dense on the leading layers and a MoE block
// on the others (QwenTargetDimensions::isMoeLayer).
struct Glm5LayerWeights final {
  Glm5MhcWeights mixerMhc;
  ops::NormWeights inputNorm;
  Glm5MixerWeights mixer;
  Glm5MhcWeights ffnMhc;
  ops::NormWeights ffnNorm;
  std::variant<Glm5DenseFfnWeights, ops::BlockMoeWeights> ffn;
};

struct Glm5NextWeights final : QwenTargetWeightsBase {
  Glm5NextLayout layout;
  std::vector<Glm5LayerWeights> layers;
  // The norm the head reads its last layer's rows through (output_norm).
  ops::NormWeights finalNorm;
};

[[nodiscard]] Glm5NextWeights loadGlm5NextWeights(metal::MetalBackend &backend, Glm5NextLayout layout,
                                                  const QwenTargetFiles &files);

// Its GGUF holds no streamed table (ModelFactory.cpp loadTarget).
struct SparseRowStoreOptions;
[[nodiscard]] SparseRowStoreOptions streamedTableRows(const Glm5NextLayout &layout);

// Its GGUF plan (GgufTarget.cpp Glm5Gguf). No safetensors checkpoint of
// GLM-5.3-Flash is served: its safetensors plan refuses the source.
[[nodiscard]] GgufTargetPlan ggufTargetPlan(const Glm5NextLayout &layout);
[[nodiscard]] SafetensorsTargetPlan safetensorsTargetPlan(const Glm5NextLayout &layout);

// A layer's FFN: its MoE block, null for a leading layer's, and a leading
// layer's dense SwiGLU, empty for the others.
[[nodiscard]] const ops::BlockMoeWeights *qwenMoeBlock(const Glm5LayerWeights &layer) noexcept;
[[nodiscard]] std::optional<ops::SwiGluProjections> denseFfn(const Glm5LayerWeights &layer) noexcept;

// The projections of a layer's mixer, of either kind (Glm5MixerWeights) or of
// one: the DSA layer's indexer projections among them.
void includeMixer(QwenTargetGeometry &geometry, const Glm5KdaWeights &mixer);
void includeMixer(QwenTargetGeometry &geometry, const Glm5DsaWeights &mixer);
inline void includeMixer(QwenTargetGeometry &geometry, const Glm5MixerWeights &mixer) {
  std::visit([&](const auto &kind) { includeMixer(geometry, kind); }, mixer);
}
// The projections a GLM-5.3-Flash target's mHC mixes dispatch.
void includeFamilyProjections(QwenTargetGeometry &geometry, const Glm5NextWeights &weights);

// The family's target, whose layers run its KDA, DSA and mHC kernels, lands
// with them; a build without them refuses it here.
[[nodiscard]] std::unique_ptr<QwenTarget> makeQwenTarget(const Glm5NextWeights &weights,
                                                         const QwenTargetGeometry &geometry,
                                                         metal::MetalBackend &backend,
                                                         const ops::ExecutionPlans &operators,
                                                         uint32_t prefillChunks);
// The step scratch a GLM-5.3-Flash target keeps itself
// (Glm5NextTarget.cpp): the streams, the mHC mixes' rows and the DSA
// indexer's, as the Qwen4 architecture's (model/Qwen4Steps.cpp).
[[nodiscard]] QwenTargetScratchBytes qwenTargetScratchBytes(const Glm5NextLayout &layout,
                                                            const QwenTargetGeometry &geometry,
                                                            uint32_t prefillChunks, uint64_t tableRowBytes);

} // namespace splash::model
