#include "model/Step35.hpp"

#include "model/QwenTargetLoader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace splash::model {
namespace {

// An attention layer's mixer sections, in file order: its fused q, k and v
// projection (the packed rows of each query head's queries and, replicated
// over them, its gate row, then the keys and values), the q and k norms and
// its output projection. A full-attention layer's packed rows and attention
// width are its own (QwenTargetDimensions::perLayerAttentionHeads), a sliding
// layer's the layout's.
QwenAttentionWeights readStep35Attention(WeightFile &file, const BlockTargetFormat &format,
                                         const Step35Layout &layout, uint32_t index) {
  const bool windowed = (layout.slidingLayers >> index & 1) != 0;
  const uint32_t queryHeads = layout.attentionQueryHeadsFor(windowed);
  const uint32_t attentionWidth = queryHeads * layout.attentionHeadDimension;
  const uint32_t kvWidth = 2 * layout.attentionKvHeads * layout.attentionHeadDimension;
  QwenAttentionWeights attention;
  attention.inputProjection =
      format.fused(file, 2 * attentionWidth + kvWidth, layout.hiddenSize, {"attn-q", "attn-k", "attn-v"});
  attention.queryNorm = format.norm(file, layout.attentionHeadDimension, "query-norm");
  attention.keyNorm = format.norm(file, layout.attentionHeadDimension, "key-norm");
  attention.outputProjection = format.projection(file, layout.hiddenSize, attentionWidth, "attention-output");
  return attention;
}

} // namespace

// A layer image holds its input norm, its attention (readStep35Attention),
// the norm before its FFN and the FFN: a leading layer's dense gate, up and
// down, another's MoE block (readMoeBlock) with its selection bias, whose
// blocks are the MoE layers' in order (GgufImage.cpp Step35Gguf). The head
// image holds the final norm, the GGUF's rope_freqs (checked against the
// layout's factors) and the logits.
Step35Weights loadStep35Weights(metal::MetalBackend &backend, Step35Layout layout, const QwenTargetFiles &files) {
  return loadQwenTarget<Step35Weights>(
      backend, layout, files, [&](auto &loader, const BlockTargetFormat &format, const MoeExperts &experts) {
        Step35Weights result;
        result.layout = layout;
        result.layers.reserve(layout.layers);
        for (uint32_t index = 0; index < layout.layers; ++index) {
          WeightFile file = loader.layer(index);
          Step35LayerWeights &layer = result.layers.emplace_back();
          layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
          layer.mixer = readStep35Attention(file, format, layout, index);
          layer.postAttentionNorm = format.norm(file, layout.hiddenSize, "post-attention-norm");
          if (layout.isMoeLayer(index)) {
            layer.ffn = readMoeBlock(file, layout, experts, layout.moeBlock(index));
          } else {
            layer.ffn = Step35DenseFfnWeights{
                format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-gate"),
                format.projection(file, layout.intermediateSize, layout.hiddenSize, "mlp-up"),
                format.projection(file, layout.hiddenSize, layout.intermediateSize, "mlp-down")};
          }
          file.finish();
          result.files.push_back(file.record());
        }
        {
          WeightFile file = loader.head();
          result.finalNorm = format.norm(file, layout.hiddenSize, "final-norm");
          // The full-attention layers' RoPE factors, which the runtime's
          // second inverse-frequency table takes from the layout
          // (RuntimeArenas.hpp): the GGUF's rope_freqs must hold them. The
          // geometry pass reads its images reserved, of no memory
          // (WeightImages released): the section is consumed either way, the
          // values compared where they are host visible.
          const metal::MetalBuffer factors =
              file.section(uint64_t{layout.fullRotaryFactors.size()} * kFloat32Bytes, "rope-factors");
          if (const auto *values = static_cast<const float *>(factors.contents())) {
            if (!std::equal(layout.fullRotaryFactors.begin(), layout.fullRotaryFactors.end(), values)) {
              std::string detail;
              for (size_t i = 0; i < layout.fullRotaryFactors.size(); ++i)
                if (layout.fullRotaryFactors[i] != values[i]) {
                  char buf[128];
                  snprintf(buf, sizeof buf, "first diff at [%zu]: gguf %.9g vs layout %.9g", i, double(values[i]),
                           double(layout.fullRotaryFactors[i]));
                  detail = buf;
                  break;
                }
              throw WeightStoreError("the GGUF's rope_freqs do not match Step-3.7-Flash's RoPE factors: " + detail);
            }
          }
          result.logitsProjection = format.projection(file, layout.vocabularySize, layout.hiddenSize, "logits");
          // bf16 logits would round near-ties together: their spacing is
          // 0.125 at logits of 16 to 32.
          result.logitsProjection.destination = ops::FloatOutput::Float32;
          file.finish();
          result.files.push_back(file.record());
        }
        {
          WeightFile file = loader.embedding();
          result.tokenEmbedding = format.embedding(file, layout.vocabularySize, layout.hiddenSize);
          file.finish();
          result.files.push_back(file.record());
        }
        return result;
      });
}

const ops::BlockMoeWeights *qwenMoeBlock(const Step35LayerWeights &layer) noexcept {
  return std::get_if<ops::BlockMoeWeights>(&layer.ffn);
}

std::optional<ops::SwiGluProjections> denseFfn(const Step35LayerWeights &layer) noexcept {
  if (const auto *dense = std::get_if<Step35DenseFfnWeights>(&layer.ffn)) return dense->projections();
  return std::nullopt;
}

} // namespace splash::model
