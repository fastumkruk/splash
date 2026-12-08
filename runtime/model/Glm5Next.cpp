#include "model/Glm5Next.hpp"

#include "model/GgufImage.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace splash::model {

namespace {

// The mHC mix's fn projection: a small projection of fewer rows than a plane
// tile (gguf::Builder::smallProjection), F32 or BF16 rows as stored or a
// quantized tensor of whole tiles, its rows past `rows` zero; the
// projection's columns to a whole tile, those past its rows padding
// (Inkling2Loop.cpp readTaps).
ops::Projection readSmallProjection(WeightFile &file, uint32_t rows, uint32_t inputs, std::string_view label) {
  ops::QuantizedSegment segment = readQuantizedSegment(file, label);
  if ((segment.outputSize != rows && segment.outputSize != gguf::tiledRows(rows)) || segment.inputSize != inputs)
    throw WeightStoreError("GGUF tensor does not match the layout: " + std::string(label));
  return {static_cast<uint32_t>(gguf::tiledRows(rows)), inputs, ops::BlockWeights{{std::move(segment)}}};
}

// A tensor [rows, inputs] of float rows (the DSA indexer's F32 score
// projection) as its image holds it (gguf::Builder::floatTensor): F32 or BF16
// rows as a float kernel runs them, another type's the F32 values the GPU
// decodes from its rows.
ops::Projection readFloatProjection(WeightFile &file, uint32_t rows, uint32_t inputs, std::string_view label) {
  ops::QuantizedSegment segment = readFloatSegment(file, label);
  if (segment.outputSize != rows || segment.inputSize != inputs)
    throw WeightStoreError("GGUF tensor does not match the layout: " + std::string(label));
  return {rows, inputs, ops::BlockWeights{{std::move(segment)}}};
}

// One mHC mix, in the image's order (GgufImage.cpp Glm5Gguf::mhcImage).
Glm5MhcWeights readMhc(WeightFile &file, const Glm5NextLayout &layout, std::string_view label) {
  Glm5MhcWeights mhc;
  const std::string stem(label);
  mhc.fn = readSmallProjection(file, layout.mhcMixDimension, layout.streamWidth(), stem + "-fn");
  mhc.base = file.section(uint64_t{layout.mhcMixDimension} * kFloat32Bytes, stem + "-base");
  mhc.scale = file.section(3 * kFloat32Bytes, stem + "-scale");
  return mhc;
}

// A KDA layer's mixer, in the image's order (Glm5Gguf::kdaMixerImage).
Glm5KdaWeights readKdaMixer(WeightFile &file, const BlockTargetFormat &format, const Glm5NextLayout &layout) {
  Glm5KdaWeights mixer;
  const uint32_t hidden = layout.hiddenSize, width = layout.gdnValueHeads * layout.gdnHeadDimension,
                 rank = layout.gdnHeadDimension;
  mixer.queries = format.projection(file, width, hidden, "kda-queries");
  mixer.keys = format.projection(file, width, hidden, "kda-keys");
  mixer.values = format.projection(file, width, hidden, "kda-values");
  mixer.convolution =
      file.section(uint64_t{layout.convolutionDimension} * kGdnConvolutionTaps * 2, "kda-convolution");
  mixer.forgetDown = format.projection(file, rank, hidden, "kda-forget-down");
  mixer.forgetUp = format.projection(file, width, rank, "kda-forget-up");
  mixer.gateDown = format.projection(file, rank, hidden, "kda-gate-down");
  mixer.gateUp = format.projection(file, width, rank, "kda-gate-up");
  mixer.beta = format.projection(file, layout.gdnValueHeads, hidden, "kda-beta");
  mixer.decay = file.section(uint64_t{layout.gdnValueHeads} * kFloat32Bytes, "kda-decay");
  mixer.timeBias = file.section(uint64_t{width} * kFloat32Bytes, "kda-time-bias");
  mixer.mixerNorm = format.norm(file, layout.gdnHeadDimension, "kda-mixer-norm");
  mixer.outputProjection = format.projection(file, hidden, width, "kda-output");
  return mixer;
}

// A DSA layer's indexer, in the image's order (Glm5Gguf::dsaMixerImage).
Glm5IndexerWeights readIndexer(WeightFile &file, const BlockTargetFormat &format, const Glm5NextLayout &layout) {
  Glm5IndexerWeights indexer;
  indexer.key = format.projection(file, layout.indexerHeadDimension, layout.hiddenSize, "indexer-key");
  indexer.keyNorm = format.norm(file, layout.indexerHeadDimension, "indexer-key-norm");
  indexer.keyNormBias =
      file.section(uint64_t{layout.indexerHeadDimension} * kFloat32Bytes, "indexer-key-norm-bias");
  indexer.query = format.projection(file, uint64_t{layout.indexerHeads} * layout.indexerHeadDimension,
                                    layout.qLoraRank, "indexer-query");
  indexer.scores = readFloatProjection(file, layout.indexerHeads, layout.hiddenSize, "indexer-scores");
  // The indexer scores in fp32 (ops::BlockIndexer).
  indexer.scores.destination = ops::FloatOutput::Float32;
  indexer.compressorGate =
      format.projection(file, layout.indexerHeadDimension, layout.hiddenSize, "indexer-compressor-gate");
  indexer.compressorEncoding = file.section(uint64_t{layout.indexerHeadDimension} * layout.indexerBlockTokens *
                                                kFloat32Bytes,
                                            "indexer-compressor-encoding");
  return indexer;
}

// A DSA layer's attention, in the image's order (Glm5Gguf::dsaMixerImage).
Glm5DsaWeights readDsaMixer(WeightFile &file, const BlockTargetFormat &format, const Glm5NextLayout &layout) {
  Glm5DsaWeights mixer;
  const uint32_t hidden = layout.hiddenSize;
  mixer.queryDown = format.projection(file, layout.qLoraRank, hidden, "dsa-query-down");
  mixer.queryDownNorm = format.norm(file, layout.qLoraRank, "dsa-query-down-norm");
  mixer.queryUp = format.projection(file, layout.attentionWidth, layout.qLoraRank, "dsa-query-up");
  mixer.kvLatent = format.projection(file, layout.kvLoraRank, hidden, "dsa-kv-latent");
  mixer.kvLatentNorm = format.norm(file, layout.kvLoraRank, "dsa-kv-latent-norm");
  // The per-head K and V expansions of the latent, native Q8_0 rows as the
  // image holds them (GgufImage.cpp Glm5Gguf::dsaMixerImage, a router's
  // rows), which glm_mla.metal's absorb and expand run directly.
  mixer.keysExpand = readFloatProjection(file, layout.kvLoraRank * layout.mlaHeads, layout.qkNopeHeadDimension,
                                         "dsa-keys-expand");
  mixer.valuesExpand = readFloatProjection(file, uint64_t{layout.vHeadDimension} * layout.mlaHeads,
                                           layout.kvLoraRank, "dsa-values-expand");
  mixer.outputProjection = format.projection(file, hidden, layout.attentionWidth, "dsa-output");
  mixer.indexer = readIndexer(file, format, layout);
  return mixer;
}

// Reads GLM-5.3-Flash through the files of its images, in the image's order:
// per layer the mHC mix, the norm, the mixer (KDA or DSA), the FFN's mix and
// norm and the FFN, then the head and the token embedding.
template <class Loader>
Glm5NextWeights readGlm5NextWeights(const Glm5NextLayout &layout, Loader &&files, const BlockTargetFormat &format,
                                    const MoeExperts &experts) {
  Glm5NextWeights result;
  result.layout = layout;
  result.layers.reserve(layout.layers);
  for (uint32_t index = 0; index < layout.layers; ++index) {
    WeightFile file = files.layer(index);
    Glm5LayerWeights &layer = result.layers.emplace_back();
    layer.mixerMhc = readMhc(file, layout, "mixer-mhc");
    layer.inputNorm = format.norm(file, layout.hiddenSize, "input-norm");
    layer.mixer = layout.isFullAttentionLayer(index)
                      ? Glm5MixerWeights{readDsaMixer(file, format, layout)}
                      : Glm5MixerWeights{readKdaMixer(file, format, layout)};
    layer.ffnMhc = readMhc(file, layout, "ffn-mhc");
    layer.ffnNorm = format.norm(file, layout.hiddenSize, "ffn-norm");
    if (layout.isMoeLayer(index)) {
      layer.ffn = readMoeBlock(file, layout, experts, layout.moeBlock(index));
    } else {
      layer.ffn = Glm5DenseFfnWeights{format.projection(file, layout.intermediateSize, layout.hiddenSize, "ffn-gate"),
                                      format.projection(file, layout.intermediateSize, layout.hiddenSize, "ffn-up"),
                                      format.projection(file, layout.hiddenSize, layout.intermediateSize, "ffn-down")};
    }
    file.finish();
    result.files.push_back(file.record());
  }
  readQwenTargetHead(result, layout, files, format);
  return result;
}

} // namespace

// Throws unless every dimension of GLM-5.3-Flash's layout is set and the
// dimensions agree: the KDA's where its KDA layers' shapes take them, the
// MLA's, the mHC's and the MoE's. The hybrid's checks do not read it
// (requireQwenLayout): its attention keeps no per-head K/V and its RoPE
// rotates nothing.
void requireGlm5Layout(const Glm5NextLayout &layout) {
  const auto zero = [](auto... dimensions) { return ((dimensions == 0) || ...); };
  if (zero(layout.nativeContextTokens, layout.layers, layout.hiddenSize, layout.vocabularySize, layout.packedGdnWidth,
           layout.packedFullWidth, layout.convolutionDimension, layout.gdnKeyHeads, layout.gdnValueHeads,
           layout.gdnHeadDimension, layout.attentionWidth, layout.attentionQueryHeads, layout.mlaHeads,
           layout.qLoraRank, layout.kvLoraRank, layout.qkNopeHeadDimension, layout.vHeadDimension,
           layout.fullAttentionPeriod, layout.maskToken, layout.intermediateSize, layout.experts,
           layout.expertsPerToken, layout.expertIntermediateSize, layout.sharedExpertSlices, layout.leadingDenseLayers,
           layout.hyperConnections, layout.indexerHeads, layout.indexerHeadDimension, layout.indexerTopBlocks,
           layout.indexerBlockTokens, layout.mhcMixDimension, layout.hyperSinkhornIterations) ||
      zero(layout.stopTokens.ids[0]))
    throw WeightStoreError("GLM-5.3-Flash's layout contains a zero dimension");
  const uint32_t valueWidth = layout.gdnValueHeads * layout.gdnHeadDimension;
  if (layout.convolutionDimension != (2 * uint64_t{layout.gdnKeyHeads} + layout.gdnValueHeads) * layout.gdnHeadDimension ||
      layout.gdnValueHeads != layout.gdnKeyHeads ||
      layout.packedGdnWidth != layout.convolutionDimension + 2 * valueWidth + layout.gdnValueHeads ||
      layout.attentionWidth != uint64_t{layout.mlaHeads} * layout.qkNopeHeadDimension ||
      layout.attentionKvHeads != 1 || layout.kvLoraRank != layout.attentionHeadDimension ||
      layout.packedFullWidth !=
          layout.qLoraRank + layout.kvLoraRank + 2 * layout.indexerHeadDimension + layout.indexerHeads ||
      !layout.expertSelectionBias || layout.expertRoutedScale <= 0.0F ||
      layout.expertsPerToken > layout.experts || layout.leadingDenseLayers >= layout.layers ||
      !layout.kvLayout().valid() || !layout.gdnStateLayout().valid())
    throw WeightStoreError("GLM-5.3-Flash's layout is inconsistent");
}

Glm5NextWeights loadGlm5NextWeights(metal::MetalBackend &backend, Glm5NextLayout layout,
                                    const QwenTargetFiles &files) {
  requireGlm5Layout(layout);
  const uint64_t allocationBaseline = backend.memoryStats().allocatedBytes;
  const MoeExperts experts = openMoeExperts(backend, files, layout);
  Glm5NextWeights weights = [&] {
    if (const auto *gguf = std::get_if<std::reference_wrapper<GgufTargetLoader>>(&files))
      return readGlm5NextWeights(layout, gguf->get(), BlockTargetFormat{}, experts);
    SafetensorsTargetLoader &safetensors = std::get<std::reference_wrapper<SafetensorsTargetLoader>>(files).get();
    return readGlm5NextWeights(layout, safetensors,
                               BlockTargetFormat{safetensors.float32Norms(), ops::GdnHeadOrder::Grouped}, experts);
  }();
  weights.experts = experts.store;
  weights.manifestFingerprintSha256 = weightManifestFingerprint(weights.files);
  weights.actualAllocatedBytes = metal::allocationDelta(allocationBaseline, backend.memoryStats().allocatedBytes);
  return weights;
}

GgufTargetPlan ggufTargetPlan(const Glm5NextLayout &layout) { return ggufTargetPlan<Glm5NextLayout>(layout); }

SparseRowStoreOptions streamedTableRows(const Glm5NextLayout &) { return {}; }

// GLM-5.3-Flash loads from a GGUF alone: no safetensors checkpoint of it is
// served, so its safetensors plan refuses the source instead of planning one
// its images could not read (Glm5Gguf plans the KDA, DSA and mHC tensors a
// checkpoint names otherwise).
SafetensorsTargetPlan safetensorsTargetPlan(const Glm5NextLayout &) {
  throw std::invalid_argument("GLM-5.3-Flash loads from a GGUF alone: no safetensors checkpoint of it is served");
}

const ops::BlockMoeWeights *qwenMoeBlock(const Glm5LayerWeights &layer) noexcept {
  return std::get_if<ops::BlockMoeWeights>(&layer.ffn);
}

std::optional<ops::SwiGluProjections> denseFfn(const Glm5LayerWeights &layer) noexcept {
  if (const auto *dense = std::get_if<Glm5DenseFfnWeights>(&layer.ffn)) return dense->projections();
  return std::nullopt;
}

void includeMixer(QwenTargetGeometry &geometry, const Glm5KdaWeights &mixer) {
  geometry.include(mixer.queries);
  geometry.include(mixer.keys);
  geometry.include(mixer.values);
  geometry.include(mixer.forgetDown);
  geometry.include(mixer.forgetUp);
  geometry.include(mixer.gateDown);
  geometry.include(mixer.gateUp);
  geometry.include(mixer.beta);
  geometry.include(mixer.outputProjection);
}

void includeMixer(QwenTargetGeometry &geometry, const Glm5DsaWeights &mixer) {
  geometry.include(mixer.queryDown);
  geometry.include(mixer.queryUp);
  geometry.include(mixer.kvLatent);
  geometry.include(mixer.keysExpand);
  geometry.include(mixer.valuesExpand);
  geometry.include(mixer.outputProjection);
  geometry.include(mixer.indexer.key);
  geometry.include(mixer.indexer.query);
  geometry.include(mixer.indexer.scores);
  geometry.include(mixer.indexer.compressorGate);
}

void includeFamilyProjections(QwenTargetGeometry &geometry, const Glm5NextWeights &weights) {
  for (const Glm5LayerWeights &layer : weights.layers) {
    geometry.include(layer.mixerMhc.fn);
    geometry.include(layer.ffnMhc.fn);
  }
}

// GLM-5.3-Flash's target runs its KDA, DSA and mHC kernels, which land with
// the GLM build stage that adds them; a build without them refuses it here.
std::unique_ptr<QwenTarget> makeQwenTarget(const Glm5NextWeights &, const QwenTargetGeometry &, metal::MetalBackend &,
                                           const ops::ExecutionPlans &, uint32_t) {
  throw std::invalid_argument("GLM-5.3-Flash's target kernels (KDA, DSA and mHC) are not in this build");
}

} // namespace splash::model
