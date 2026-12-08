// GLM-5.3-Flash's target (model/Glm5Next.hpp): its layers over the blocks
// every Qwen target shares (model/QwenTarget.hpp), composed the way its
// family differs from the Qwen4 architecture's (model/Qwen4ExpTarget.cpp,
// whose step scratch it follows).
//  - The residual is hyperConnections fp32 streams: every block reads the
//    mHC mix of them (ops::GlmMhc: the streams' flatten norm, the fn float
//    projection of the mix coefficients, the Sinkhorn gates) and joins back
//    through the mix's post gates; the head reads the streams' mean through
//    the final norm.
//  - A KDA layer's mixer is ops::Kda over its packed rows (its separate q,
//    k, v, forget and gate projections packed into the slices the kernels
//    read), its output projection into the streams' branch.
//  - A DSA layer's attention is its MLA (ops::GlmMla): the q LoRA absorbed
//    per head into the latent's width and the latent KV stored token-major,
//    the shared sparse attention over the blocks its DSA indexer (ops::GlmDsa)
//    selects, and the per-head V expansion before the output projection.

#include "model/Glm5Next.hpp"

#include "Checked.hpp"
#include "metal/abi/BlockIndexer.h"
#include "model/QwenTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "ops/AneFfn.hpp"
#include "ops/BlockIndexer.hpp"
#include "ops/Embedding.hpp"
#include "ops/GlmDsa.hpp"
#include "ops/GlmMhc.hpp"
#include "ops/GlmMla.hpp"
#include "ops/HyperConnection.hpp"
#include "ops/Kda.hpp"
#include "ops/MoE.hpp"
#include "ops/PagedAttention.hpp"
#include "ops/PageStorage.hpp"
#include "ops/RowCopy.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace splash::model {
namespace {

constexpr uint32_t kLanes = ExecutionLimits::maximumBatchWidth;
constexpr uint32_t kChunkRows = ExecutionLimits::prefillTokenBudget;
// The DSA selection scores a prefill chunk's rows in batches, which bounds
// its score scratch (a row scores every block of the context): of this many
// rows (Qwen4Steps' kPrefillScoreRows), a verify scores every lane's rows at
// once.
constexpr uint32_t kPrefillScoreRows = 64;
constexpr uint32_t kQueryWidth = GLM_DSA_HEADS * GLM_DSA_DIMENSION;

template <class T> constexpr uint64_t bytesFor(uint64_t elements) noexcept { return elements * sizeof(T); }

ops::HyperShape hyperShape(const QwenTargetGeometry &g) { return {g.hiddenSize, g.hyperConnections, g.hyperRank}; }
ops::GlmMhcShape mhcShape(const QwenTargetGeometry &g) {
  return {g.hyperConnections, g.hiddenSize, g.mhcMixDimension, 1e-6F, g.hyperSinkhornIterations};
}
ops::KdaShape kdaShape(const QwenTargetGeometry &g) {
  return {g.gdnKeyHeads,        g.gdnValueHeads, g.gdnHeadDimension, g.convolutionDimension,
          g.packedGdnWidth,   g.gdnSigmoidGate, g.kdaGateLowerBound};
}

// The DSA blocks whose last row is one of `rows` rows from `position`.
constexpr uint32_t blockCount(uint64_t position, uint32_t rows) noexcept {
  return static_cast<uint32_t>((position + rows) / GLM_DSA_BLOCK - position / GLM_DSA_BLOCK);
}
// A prefill chunk's blocks, each sequence's after the one before it: a
// sequence completes at most one block more than its rows hold whole, and a
// chunk holds at most a sequence per lane. A verify lane's: those a path of
// a verify block's most rows may complete.
constexpr uint64_t chunkBlockBytes(const QwenTargetGeometry &g) noexcept {
  return (kChunkRows / GLM_DSA_BLOCK + g.lanes) * sizeof(BlockIndexerBlock);
}
constexpr uint32_t kBlockRows = ExecutionLimits::targetVerifyRows;
constexpr uint64_t kLaneBlockBytes =
    (kBlockRows + GLM_DSA_BLOCK - 1) / GLM_DSA_BLOCK * sizeof(BlockIndexerBlock);

// The words of a row's DSA bitmap in a window of `contextTokens`: as the QSA
// bitmaps' (Qwen4Steps.cpp), whose block width GLM_DSA_BLOCK matches.
constexpr uint32_t maskWords(uint32_t contextTokens) {
  return ((contextTokens + SPLASH_SPECULATIVE_SCRATCH_TOKENS) / GLM_DSA_BLOCK + 1 + BLOCK_INDEXER_TILE_SLACK + 31) /
         32;
}
uint32_t maskWords(const QwenTargetGeometry &g) { return maskWords(g.contextTokens()); }
uint32_t scoreStride(const QwenTargetGeometry &g) { return maskWords(g) * 32; }

// The attention's tiles of rows, whose block masks become a block list each
// (ops::PagedAttention::addBlockLists): a prompt row attends at most its top
// blocks and the block of its tail; a verify row its top blocks before its
// lane's anchor's block and, from it on, blocks of its lane's K/V slots, which
// a verify block's rows span (kSlotBlocks): no more of those than a tile has
// rows, so a tile's list holds at most this many entries.
constexpr uint32_t kTileRows = SPLASH_ATTENTION_TILE_ROWS;
constexpr uint32_t kSlotBlocks = (SPLASH_TARGET_VERIFY_ROWS + 2 * GLM_DSA_BLOCK - 2) / GLM_DSA_BLOCK;
static_assert(kSlotBlocks <= kTileRows, "a tile's list holds its lane's slot blocks beside its rows' top blocks");
uint32_t listStride(const QwenTargetGeometry &g) { return kTileRows * (g.indexerTopBlocks + 1); }

// The scratch of a step's rows (a prefill chunk's or a decode step's): the
// fp32 residual streams and the zero rows the blocks add their output to, the
// mHC mixes' flat rows, coefficients, mixed rows and gates, a block's branch,
// the KDA mixers' low-rank, gate, beta and forget rows and decay gates, the
// DSA layers' q LoRA and latent rows, expanded rows and the indexer's fp32
// projections, prepared queries, score weights, raw keys and gates (a decode
// step's of every attention layer in dsaKeysGates, the fp32 gates at
// gatesOffset after the bf16 keys, which its commit reads), scores of
// scoreRows rows of scoreStride each, block bitmaps of maskWords words per
// row, and the block lists of the attention's tiles of rows (listStride
// entries each, ops::AttentionBlocks) with their counts; a decode step's also
// its rows' block keys of every attention layer and row masks (ops::GlmDsa::
// addTreePool, addTreeSelect).
struct GlmScratch final {
  metal::MetalBuffer streams;
  metal::MetalBuffer zeros;
  metal::MetalBuffer flat;
  metal::MetalBuffer mixes;
  metal::MetalBuffer mixed;
  metal::MetalBuffer gates;
  metal::MetalBuffer branch;
  metal::MetalBuffer qDown;
  metal::MetalBuffer qrNorm;
  metal::MetalBuffer queryMla;
  metal::MetalBuffer kvDown;
  metal::MetalBuffer latent;
  metal::MetalBuffer expanded;
  metal::MetalBuffer lowDown;
  metal::MetalBuffer kdaZ;
  metal::MetalBuffer kdaBeta;
  metal::MetalBuffer kdaF;
  metal::MetalBuffer kdaDecay;
  metal::MetalBuffer indexerQuery;
  metal::MetalBuffer indexerKey;
  metal::MetalBuffer indexerGate;
  metal::MetalBuffer dsaWeights;
  metal::MetalBuffer dsaQueries;
  metal::MetalBuffer dsaKeys;
  metal::MetalBuffer dsaGates;
  metal::MetalBuffer dsaKeysGates;
  metal::MetalBuffer dsaBlockKeys;
  metal::MetalBuffer dsaScores;
  metal::MetalBuffer dsaMask;
  metal::MetalBuffer dsaLists;
  metal::MetalBuffer dsaListCounts;
  metal::MetalBuffer dsaRowMasks;
  uint32_t scoreRows = 0;
  uint32_t scoreStride = 0;
  uint32_t maskWords = 0;
  uint32_t listStride = 0;
  uint32_t keyLayerRows = 0;
  uint32_t gatesOffset = 0;
};

// A scratch tensor (GlmScratch): its bytes per row of a step and its fixed
// bytes, and whether a prefill group's chunks each hold their own: the
// residual streams, which a layer's post reads after the group's load of the
// layer's experts (QwenTarget::addPrefill).
struct Tensor final {
  metal::MetalBuffer GlmScratch::*field;
  uint64_t rowBytes;
  uint64_t fixedBytes;
  bool carried;
};

// A step's DSA keys and gates: a prefill chunk's of the layer it runs, which
// its pool reads; a decode step's of every attention layer in one buffer (the
// bf16 keys, then the fp32 gates at gatesOffset, GLM_DSA_PENDING's layout),
// which its commit reads after the last, as it does a decode step's block keys
// (ops::GlmDsa::addTreePool).
uint64_t keysFixedBytes(const QwenTargetGeometry &g) {
  return uint64_t{g.attentionLayerCount()} * g.stepRows() *
         (GLM_DSA_DIMENSION * sizeof(uint16_t) + GLM_DSA_DIMENSION * sizeof(float));
}
uint64_t gatesOffsetBytes(const QwenTargetGeometry &g) {
  return uint64_t{g.attentionLayerCount()} * g.stepRows() * GLM_DSA_DIMENSION * sizeof(uint16_t);
}

// A prefill chunk's or a decode step's tensors.
std::vector<Tensor> tensors(const QwenTargetGeometry &g, bool decode) {
  const uint32_t valueWidth = g.gdnValueHeads * g.gdnHeadDimension;
  const uint32_t scoreRows = decode ? g.stepRows() : kPrefillScoreRows;
  std::vector<Tensor> result{
      {&GlmScratch::streams, bytesFor<float>(g.streamWidth()), 0, true},
      {&GlmScratch::zeros, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&GlmScratch::flat, bytesFor<uint16_t>(g.streamWidth()), 0, false},
      {&GlmScratch::mixes, bytesFor<float>(g.mhcMixDimension), 0, false},
      {&GlmScratch::mixed, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&GlmScratch::gates,
       bytesFor<float>(uint64_t{g.hyperConnections} * (1 + g.hyperConnections)), 0, false},
      {&GlmScratch::branch, bytesFor<uint16_t>(g.hiddenSize), 0, false},
      {&GlmScratch::qDown, bytesFor<uint16_t>(g.qLoraRank), 0, false},
      {&GlmScratch::qrNorm, bytesFor<uint16_t>(g.qLoraRank), 0, false},
      {&GlmScratch::queryMla, bytesFor<uint16_t>(g.attentionWidth), 0, false},
      {&GlmScratch::kvDown, bytesFor<uint16_t>(g.kvLoraRank), 0, false},
      {&GlmScratch::latent, bytesFor<uint16_t>(g.kvLoraRank), 0, false},
      {&GlmScratch::expanded, bytesFor<uint16_t>(g.attentionWidth), 0, false},
      {&GlmScratch::lowDown, bytesFor<uint16_t>(g.gdnHeadDimension), 0, false},
      {&GlmScratch::kdaZ, bytesFor<uint16_t>(valueWidth), 0, false},
      {&GlmScratch::kdaBeta, bytesFor<uint16_t>(g.gdnValueHeads), 0, false},
      {&GlmScratch::kdaF, bytesFor<uint16_t>(valueWidth), 0, false},
      {&GlmScratch::kdaDecay, bytesFor<float>(valueWidth), 0, false},
      {&GlmScratch::indexerQuery, bytesFor<float>(kQueryWidth), 0, false},
      {&GlmScratch::indexerKey, bytesFor<float>(GLM_DSA_DIMENSION), 0, false},
      {&GlmScratch::indexerGate, bytesFor<float>(GLM_DSA_DIMENSION), 0, false},
      {&GlmScratch::dsaWeights, bytesFor<float>(GLM_DSA_HEADS), 0, false},
      {&GlmScratch::dsaQueries, bytesFor<uint16_t>(kQueryWidth), 0, false},
      {&GlmScratch::dsaScores, 0, bytesFor<float>(uint64_t{scoreRows} * scoreStride(g)), false},
      {&GlmScratch::dsaMask, bytesFor<uint32_t>(maskWords(g)), 0, false},
      // A list of listStride entries per tile of rows, and a word per row
      // for the lists' counts: a step's rows fill whole tiles but the last of
      // each of its sequences (at most one a lane), which may hold fewer.
      {&GlmScratch::dsaLists, bytesFor<uint32_t>(listStride(g) / kTileRows),
       bytesFor<uint32_t>(uint64_t{g.lanes} * listStride(g)), false},
      {&GlmScratch::dsaListCounts, bytesFor<uint32_t>(1), bytesFor<uint32_t>(g.lanes), false},
  };
  if (decode) {
    // A decode step's keys and gates of every attention layer in one buffer
    // (its commit reads them after the last), its block keys of every
    // attention layer, and each row's mask of its lane's rows it attends
    // (ops::GlmDsa::addTreeSelect).
    result.push_back({&GlmScratch::dsaKeysGates, 0, keysFixedBytes(g), false});
    result.push_back({&GlmScratch::dsaBlockKeys, 0,
                      bytesFor<uint16_t>(uint64_t{g.attentionLayerCount()} * g.stepRows() * GLM_DSA_DIMENSION),
                      false});
    result.push_back({&GlmScratch::dsaRowMasks, bytesFor<uint32_t>(1), 0, false});
  } else {
    result.push_back({&GlmScratch::dsaKeys, bytesFor<uint16_t>(GLM_DSA_DIMENSION), 0, false});
    result.push_back({&GlmScratch::dsaGates, bytesFor<float>(GLM_DSA_DIMENSION), 0, false});
  }
  return result;
}

uint64_t bytesOf(const Tensor &tensor, uint64_t rows) noexcept { return tensor.rowBytes * rows + tensor.fixedBytes; }

// Where the scratch's regions start and the bytes of each of its buffers.
struct Layout final {
  uint64_t prefillBlocks = 0;
  uint64_t prefillBytes = 0;
  uint64_t decodeBlocks = 0;
  uint64_t decodeBytes = 0;
};

Layout layout(const QwenTargetGeometry &g, uint32_t chunks) {
  Layout result;
  for (const Tensor &tensor : tensors(g, false))
    result.prefillBlocks += alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? chunks : 1);
  result.prefillBytes = result.prefillBlocks + alignUp(chunkBlockBytes(g)) * chunks;
  for (const Tensor &tensor : tensors(g, true))
    result.decodeBlocks += alignUp(bytesOf(tensor, decodeStorageRows(g.lanes)));
  result.decodeBytes = result.decodeBlocks + alignUp(g.lanes * kLaneBlockBytes);
  return result;
}

template <class T> T *contents(const metal::MetalBuffer &buffer) {
  if (!buffer.contents()) throw std::logic_error("GLM's step scratch is not CPU-visible");
  return static_cast<T *>(buffer.contents());
}

// The records of the blocks whose last row is one of `rows` rows from
// `position`: each its first token's position and, without RoPE, zero
// rotations, which glm_dsa_pool does not read.
void writeBlocks(uint64_t position, uint32_t rows, BlockIndexerBlock *out) {
  for (uint64_t last = position; last < position + rows; ++last) {
    if (last % GLM_DSA_BLOCK != GLM_DSA_BLOCK - 1) continue;
    *out++ = {static_cast<uint32_t>(last + 1 - GLM_DSA_BLOCK), {0, 0, 0}};
  }
}

// A prompt chunk's rows as its layout holds them
// (QwenTargetPrefillBuffers::laneRows): its sequences' `rows` rows, each at
// most the longest's.
ops::LayoutRows promptRows(std::span<const QwenTargetPrefillSequence> sequences, uint32_t rows) {
  uint32_t longest = 0;
  for (const QwenTargetPrefillSequence &sequence : sequences) longest = std::max(longest, sequence.rows);
  return {static_cast<uint32_t>(sequences.size()), rows, longest};
}

// Where each attention layer's DSA index sits in the extents of `kv` that
// index tables reach (kv::PageStorage::writeIndexEntries).
std::vector<uint32_t> indexOffsets(const kv::PageStorage &kv, uint32_t layers) {
  std::vector<uint32_t> result;
  for (uint32_t layer = 0; layer < layers; ++layer) result.push_back(kv.indexOffset(layer));
  return result;
}

// The rows of a DSA projection, of `segments` a single float segment each
// (Glm5Next.cpp readIndexer), each on the float tile of its own width: in one
// dispatch when the two take the same tile.
ops::FloatProjection floatProjection(const ops::Linear &linear, const ops::Projection &weights,
                                     metal::MetalBuffer output, uint32_t rows) {
  const auto &segments = weights.blocks().segments;
  if (segments.size() != 1 || !segments.front().isFloat())
    throw std::invalid_argument("the DSA indexer projections are single float segments");
  return ops::FloatProjection{&segments.front(), std::move(output), weights.outputSize, 0,
                              linear.ggufFloatTile(rows, weights.outputSize, segments.front().formatId)};
}

// The native rows of a per-head expansion of the latent (attn_k_b, attn_v_b),
// which the MLA kernels read (Glm5Gguf::dsaMixerImage's router).
metal::MetalBuffer nativeRows(const ops::Projection &weights) {
  const auto &segments = weights.blocks().segments;
  if (segments.size() != 1 || !segments.front().isFloat())
    throw std::invalid_argument("the MLA expansions are single row segments");
  return segments.front().plane0;
}

} // namespace

// The DSA blocks a prefill sequence's rows complete, which its attention
// layers pool: `count` BlockIndexerBlock records (none without a block).
struct GlmBlocks final {
  metal::MetalBuffer records;
  uint32_t count = 0;
};

// The DSA blocks a verify step's lanes may complete: lane l's counts[l]
// records from record l * laneRecords of `records`, those a path of a verify
// block's most rows completes from the lane's position.
struct GlmLaneBlocks final {
  metal::MetalBuffer records;
  std::array<uint32_t, ExecutionLimits::maximumBatchWidth> counts{};
  uint32_t laneRecords = 0;
};

class GlmSteps final {
public:
  // Scratch for prefill commands of up to `prefillChunks` chunks.
  GlmSteps(const QwenTargetGeometry &geometry, metal::MetalBackend &backend, uint32_t prefillChunks)
      : geometry_(geometry), backend_(backend), prefillChunks_(prefillChunks) {
    if (!prefillChunks_) throw std::invalid_argument("invalid GLM step geometry");
    const Layout bytes = layout(geometry_, prefillChunks_);
    prefill_ = backend_.allocateBuffer(bytes.prefillBytes, metal::BufferStorage::Shared, "glm-prefill-scratch");
    decode_ = backend_.allocateBuffer(bytes.decodeBytes, metal::BufferStorage::Shared, "glm-decode-scratch");
    prefillBlocksOffset_ = bytes.prefillBlocks;
    decodeBlocksOffset_ = bytes.decodeBlocks;
    uint64_t cursor = 0;
    for (const Tensor &tensor : tensors(geometry_, false)) {
      prefillTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, cursor});
      cursor += alignUp(bytesOf(tensor, kChunkRows)) * (tensor.carried ? prefillChunks_ : 1);
    }
    cursor = 0;
    for (const Tensor &tensor : tensors(geometry_, true)) {
      decodeTensors_.push_back({tensor.field, tensor.rowBytes, tensor.fixedBytes, tensor.carried, cursor});
      cursor += alignUp(bytesOf(tensor, decodeStorageRows(geometry_.lanes)));
    }
    // The rows the blocks add their output to.
    for (const metal::MetalBuffer &zeros :
         {prefillScratch(0).zeros, verifyScratch(decodeStorageRows(geometry_.lanes)).zeros})
      std::memset(zeros.contents(), 0, zeros.sizeBytes());
  }

  // The scratch of a target of `geometry`.
  [[nodiscard]] static QwenTargetScratchBytes scratchBytes(const QwenTargetGeometry &geometry,
                                                           uint32_t prefillChunks) {
    const Layout bytes = layout(geometry, prefillChunks);
    return {bytes.prefillBytes, bytes.decodeBytes};
  }
  // What the constructor allocated, scratchBytes' of its geometry.
  [[nodiscard]] QwenTargetScratchBytes allocatedBytes() const noexcept {
    return {prefill_.sizeBytes(), decode_.sizeBytes()};
  }

  // Chunk `index`'s scratch of a prefill command.
  [[nodiscard]] GlmScratch prefillScratch(uint32_t index) const {
    if (index >= prefillChunks_) throw std::out_of_range("GLM prefill chunk");
    GlmScratch scratch{.scoreRows = kPrefillScoreRows,
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_)};
    for (const Placed &tensor : prefillTensors_) {
      const uint64_t bytes = tensor.rowBytes * kChunkRows + tensor.fixedBytes;
      scratch.*tensor.field =
          backend_.view(prefill_, tensor.offset + (tensor.carried ? index * alignUp(bytes) : 0), bytes);
    }
    return scratch;
  }

  // Each sequence's blocks preparePrefill wrote, which the chunk's later
  // passes over the layers read on (QwenPrefillLayers).
  [[nodiscard]] std::vector<GlmBlocks> prefillBlocks(uint32_t index, const QwenTargetPrefillChunk &chunk) const {
    if (index >= prefillChunks_) throw std::out_of_range("GLM prefill chunk");
    const metal::MetalBuffer records =
        backend_.view(prefill_, prefillBlocksOffset_ + index * alignUp(chunkBlockBytes(geometry_)),
                      chunkBlockBytes(geometry_));
    std::vector<GlmBlocks> blocks;
    uint64_t written = 0;
    for (const QwenTargetPrefillSequence &sequence : chunk.sequences) {
      const uint32_t count = blockCount(sequence.chunk.committed_tokens, sequence.rows);
      const uint64_t bytes = count * sizeof(BlockIndexerBlock);
      if (sequence.tokens.size() != sequence.rows || uint64_t{sequence.rowBegin} + sequence.rows > chunk.rows ||
          written + bytes > chunkBlockBytes(geometry_))
        throw std::invalid_argument("invalid GLM prefill sequence");
      blocks.push_back(count ? GlmBlocks{backend_.view(records, written, bytes), count} : GlmBlocks{});
      written += bytes;
    }
    return blocks;
  }

  // Writes the DSA blocks of chunk `index`'s sequences. Returns each
  // sequence's blocks.
  [[nodiscard]] std::vector<GlmBlocks> preparePrefill(uint32_t index, const QwenTargetPrefillChunk &chunk) {
    std::vector<GlmBlocks> blocks = prefillBlocks(index, chunk);
    for (size_t at = 0; at < chunk.sequences.size(); ++at) {
      const QwenTargetPrefillSequence &sequence = chunk.sequences[at];
      if (blocks[at].count)
        writeBlocks(sequence.chunk.committed_tokens, sequence.rows, contents<BlockIndexerBlock>(blocks[at].records));
    }
    return blocks;
  }

  // The scratch of a decode step's first `rows` rows, which a step's forward
  // takes at its most rows, a verify block's a lane.
  [[nodiscard]] GlmScratch verifyScratch(uint32_t rows) const {
    if (!rows || rows > decodeStorageRows(geometry_.lanes)) throw std::out_of_range("GLM verify rows");
    GlmScratch scratch{.scoreRows = geometry_.stepRows(),
                       .scoreStride = scoreStride(geometry_),
                       .maskWords = maskWords(geometry_),
                       .listStride = listStride(geometry_),
                       .keyLayerRows = geometry_.stepRows(),
                       .gatesOffset = static_cast<uint32_t>(gatesOffsetBytes(geometry_))};
    for (const Placed &tensor : decodeTensors_)
      scratch.*tensor.field = backend_.view(decode_, tensor.offset, tensor.rowBytes * rows + tensor.fixedBytes);
    // The keys and the gates of the layers in one buffer: the fp32 gates at
    // gatesOffset bytes after the bf16 keys, GLM_DSA_PENDING's layout, which
    // glm_dsa_commit's gates_offset names.
    scratch.dsaKeys = backend_.view(scratch.dsaKeysGates, 0, scratch.gatesOffset);
    scratch.dsaGates =
        backend_.view(scratch.dsaKeysGates, scratch.gatesOffset,
                      uint64_t{geometry_.attentionLayerCount()} * geometry_.stepRows() * GLM_DSA_DIMENSION *
                          sizeof(float));
    return scratch;
  }

  // Writes batch lane `lane`'s inputs of its verify rows from `position` on:
  // the records of the DSA blocks a path of a verify block's most rows from
  // it may complete.
  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &) {
    if (lane >= geometry_.lanes) throw std::invalid_argument("invalid GLM verify lane");
    preparedPositions_[lane] = position;
    if (blockCount(position, kBlockRows))
      writeBlocks(position, kBlockRows,
                  contents<BlockIndexerBlock>(backend_.view(decode_, decodeBlocksOffset_ + lane * kLaneBlockBytes,
                                                            kLaneBlockBytes)));
  }

  // The blocks prepareVerifyLane wrote for each lane of a step, whose rows
  // start at positions[lane].
  [[nodiscard]] GlmLaneBlocks verifyBlocks(std::span<const uint32_t> positions) const {
    if (positions.empty() || positions.size() > geometry_.lanes)
      throw std::invalid_argument("invalid GLM lanes");
    GlmLaneBlocks blocks{.records = backend_.view(decode_, decodeBlocksOffset_, geometry_.lanes * kLaneBlockBytes),
                         .counts = {},
                         .laneRecords = kLaneBlockBytes / sizeof(BlockIndexerBlock)};
    for (uint32_t lane = 0; lane < positions.size(); ++lane) {
      if (preparedPositions_[lane] != positions[lane])
        throw std::logic_error("a GLM verify lane's inputs were prepared for another position");
      blocks.counts[lane] = blockCount(positions[lane], kBlockRows);
    }
    return blocks;
  }

  // The positions prepareVerifyLane prepared the first `lanes` lanes for.
  [[nodiscard]] std::array<uint32_t, ExecutionLimits::maximumBatchWidth> verifyPositions(uint32_t lanes) const {
    if (!lanes || lanes > geometry_.lanes) throw std::invalid_argument("invalid GLM lanes");
    std::array<uint32_t, kLanes> positions{};
    for (uint32_t lane = 0; lane < lanes; ++lane)
      positions[lane] = static_cast<uint32_t>(preparedPositions_[lane]);
    return positions;
  }

  // The DSA pending keys and gates of `layers` attention layers from `layer`
  // on in a state cell's auxiliary state (GLM_DSA_PENDING_BYTES a layer).
  [[nodiscard]] metal::MetalBuffer dsaPending(const metal::MetalBuffer &auxiliary, uint32_t layer,
                                              uint32_t layers = 1) const {
    if (!layers || layer + layers > geometry_.attentionLayerCount())
      throw std::out_of_range("GLM DSA pending layers");
    return backend_.view(auxiliary, uint64_t{layer} * GLM_DSA_PENDING_BYTES, layers * GLM_DSA_PENDING_BYTES);
  }

private:
  // A scratch tensor placed in its buffer (tensors()).
  struct Placed final {
    metal::MetalBuffer GlmScratch::*field;
    uint64_t rowBytes;
    uint64_t fixedBytes;
    bool carried;
    uint64_t offset;
  };

  QwenTargetGeometry geometry_;
  metal::MetalBackend &backend_;
  uint32_t prefillChunks_ = 0;
  // The prefill scratch: its tensors, a carried one's per chunk, then each
  // chunk's DSA blocks from byte prefillBlocksOffset_. The decode scratch: its
  // tensors for a step's most rows, then each lane's DSA blocks from byte
  // decodeBlocksOffset_.
  metal::MetalBuffer prefill_;
  metal::MetalBuffer decode_;
  std::vector<Placed> prefillTensors_;
  std::vector<Placed> decodeTensors_;
  uint64_t prefillBlocksOffset_ = 0;
  uint64_t decodeBlocksOffset_ = 0;
  // The position each lane's verify inputs were prepared for.
  std::array<uint64_t, ExecutionLimits::maximumBatchWidth> preparedPositions_{};
};

} // namespace splash::model

namespace splash::model {
namespace {

// The draft's capture of a layer's output: the mean of its output streams,
// `rows` rows from row `sourceRow` of `streams`, into capture slot `slot` of
// the captured hidden rows from row `destinationRow`.
void addStreamCapture(metal::CommandGraph &graph, const QwenTargetGeometry &geometry, uint32_t slot,
                      metal::MetalBuffer streams, metal::MetalBuffer captured, uint32_t destinationRow,
                      uint32_t rows) {
  const uint32_t width = geometry.hiddenSize, capturedWidth = geometry.capturedHiddenSize();
  if (slot >= capturedWidth / width)
    throw std::logic_error("GLM target capture slot past the captured hidden rows");
  ops::HyperConnection::addStreamMean(graph, std::move(streams), std::move(captured),
                                      {destinationRow, capturedWidth, slot * width}, hyperShape(geometry), rows);
}

} // namespace

class Glm5NextTarget final : public QwenTarget {
public:
  // A target whose prefill commands run up to `prefillChunks` chunks.
  Glm5NextTarget(const Glm5NextWeights &weights, const QwenTargetGeometry &geometry, metal::MetalBackend &backend,
                 const ops::ExecutionPlans &operators, uint32_t prefillChunks)
      : QwenTarget(weights, geometry, backend, operators), weights_(weights),
        steps_(geometry_, backend, prefillChunks) {
    requireLayers(weights.layers.size(),
                  static_cast<size_t>(std::ranges::count_if(weights.layers, [](const Glm5LayerWeights &layer) {
                    return std::holds_alternative<Glm5DsaWeights>(layer.mixer);
                  })));
    requireSharedAttention();
    requireDraftRows(false, false);
  }

  [[nodiscard]] QwenTargetScratchBytes allocatedScratchBytes() const noexcept override {
    return steps_.allocatedBytes();
  }

  [[nodiscard]] std::vector<metal::MetalBuffer> addPrefill(metal::CommandGraph &graph,
                                                           std::span<const QwenTargetPrefillChunk> chunks,
                                                           const kv::PageStorage &kv, SpilledKvReads &spilled,
                                                           QwenPrefillLayers layers, ops::AneFfn *aneFfn) override {
    std::vector<PrefillStep> steps = prefillSteps<PrefillStep>(graph, chunks, kv, spilled, layers, aneFfn);
    const std::vector<uint32_t> offsets = indexOffsets(kv, geometry_.kvLayout.attentionLayers);
    // The inputs of the chunks' rows are written once, for their first layer.
    const bool begins = !layers.first;
    for (uint32_t index = 0; index < steps.size(); ++index) {
      PrefillStep &step = steps[index];
      planAttention(step);
      step.indexOffsets = offsets;
      if (const QwenTargetDecodeBuffers *d = step.decode) {
        // A decode step's inputs are its lanes' (prepareVerifyLane): the DSA
        // blocks a lane's rows may complete from its position.
        step.scratch = steps_.verifyScratch(decodeStorageRows(geometry_.lanes));
        std::array<uint32_t, ExecutionLimits::maximumBatchWidth> positions{};
        for (uint32_t lane = 0; lane < d->step.lanes; ++lane)
          positions[lane] = static_cast<uint32_t>(step.chunks[lane].committed_tokens);
        step.laneBlocks = steps_.verifyBlocks(std::span(positions).first(d->step.lanes));
      } else {
        step.scratch = steps_.prefillScratch(index);
        step.blocks = begins ? steps_.preparePrefill(index, chunks[index]) : steps_.prefillBlocks(index, chunks[index]);
      }
      step.ffn = {.input = step.buffers.normalized,
                  .residual = step.scratch.zeros,
                  .output = step.scratch.branch,
                  .scratch = step.buffers.moe};
      if (const QwenTargetDecodeBuffers *d = step.decode) {
        step.ffn.lanes = d->step.lanes;
        step.ffn.laneRows = step.buffers.laneRows;
      }
    }
    return addPrefillLayers(std::span(steps), *this, layers);
  }

  void prepareVerifyLane(uint32_t lane, uint64_t position, const QwenTargetRequest &request) override {
    steps_.prepareVerifyLane(lane, position, request);
  }

  // The hidden rows are the final mix normed, which the head reads as they
  // are.
  void addHeadBatch(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer,
                    metal::MetalBuffer logits, uint32_t rows, ops::LinearScratch scratch) const override {
    addHead(graph, operators_.linear(), std::move(hidden), std::move(logits), rows, scratch, {});
  }

  // Each lane's DSA pending keys and gates after its accepted path, and in
  // every attention layer the blocks the path completes into the lane's DSA
  // index, from the raw keys and block keys its verify wrote of its block,
  // beside the GDN state's commit (QwenTarget::addStateCommit's checks).
  void addStateCommit(metal::CommandGraph &graph, QwenTargetCommitBuffers buffers,
                      const ops::StepRows &step) const override {
    QwenTarget::addStateCommit(graph, buffers, step);
    const uint32_t lanes = step.lanes;
    const uint32_t layers = geometry_.kvLayout.attentionLayers;
    const GlmScratch scratch = steps_.verifyScratch(step.rows);
    std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> in, out;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      in[lane] = steps_.dsaPending(buffers.auxiliaryIn[lane], 0, layers);
      out[lane] = steps_.dsaPending(buffers.auxiliaryOut[lane], 0, layers);
    }
    const auto positions = steps_.verifyPositions(lanes);
    ops::GlmDsa::addCommit(graph,
                           {scratch.dsaKeys, scratch.dsaBlockKeys, layers, scratch.keyLayerRows,
                            buffers.retainedRows, buffers.laneRows, std::span(positions).first(lanes),
                            std::span(in).first(lanes), std::span(out).first(lanes),
                            std::span(buffers.indexTables).first(lanes), buffers.indexLayerBytes},
                           scratch.gatesOffset);
  }

  // A decode capture's KDA state folds (ops::Kda::addFold) and its DSA pending
  // keys and gates: the commit's dispatches over the lane's path's first rows
  // alone, which write no index (the lane's commit writes its blocks).
  [[nodiscard]] bool foldsState() const noexcept override { return true; }
  void addStateFold(metal::CommandGraph &graph, QwenTargetFoldBuffers buffers, uint32_t rows,
                    const ops::StepRows &step) const override {
    ops::Kda::addFold(graph,
                      {std::move(buffers.state), std::move(buffers.gdnTape), buffers.stepSlot,
                       std::move(buffers.retainedRows), std::move(buffers.fold)},
                      kdaShape(geometry_), geometry_.stateLayout.layers, rows, geometry_.stateLayout.strides(),
                      geometry_.stateLayout.cachedRecurrentLayerBytes(), geometry_.stateLayout.cachedCodes);
    const uint32_t layers = geometry_.kvLayout.attentionLayers;
    const GlmScratch scratch = steps_.verifyScratch(step.rows);
    const std::array<uint32_t, 1> anchor{buffers.position};
    const std::array<metal::MetalBuffer, 1> in{steps_.dsaPending(buffers.auxiliaryIn, 0, layers)},
        out{steps_.dsaPending(buffers.foldAuxiliary, 0, layers)};
    ops::GlmDsa::addFold(graph,
                         {.keys = scratch.dsaKeys,
                          .blockKeys = scratch.dsaBlockKeys,
                          .layers = layers,
                          .layerRows = scratch.keyLayerRows,
                          .paths = buffers.retainedRows,
                          .laneRows = buffers.laneRows,
                          .anchors = anchor,
                          .pendingIn = in,
                          .pendingOut = out},
                         scratch.gatesOffset, rows);
  }

private:
  // The shared prefill's layer loop runs the family's (QwenTarget::addPrefillLayers).
  friend class QwenTarget;

  // A step's family state: the shared one, its scratch, the DSA blocks each
  // prompt sequence's rows complete or each decode lane's rows may complete,
  // and where each attention layer's DSA index sits in the extents the index
  // tables reach.
  struct PrefillStep : QwenTarget::PrefillStep {
    GlmScratch scratch{};
    std::vector<GlmBlocks> blocks{};
    GlmLaneBlocks laneBlocks{};
    std::span<const uint32_t> indexOffsets{};
  };
  // The family's prefill layers. The streams start as the embedding's rows;
  // every block adds its rows to zeros into the branch its post joins to the
  // streams; the final mean of the streams goes through the final norm into
  // buffers.hidden[1], a decode step's into its final hidden
  // (QwenTargetDecodeBuffers::finalHidden).
  void addPrefillBegin(PrefillStep &step) const {
    ops::HyperConnection::addInit(step.graph, step.buffers.hidden[0], step.scratch.streams, hyperShape(geometry_),
                                  step.rows);
  }
  [[nodiscard]] bool attends(uint32_t index) const {
    return std::holds_alternative<Glm5DsaWeights>(weights_.layers[index].mixer);
  }
  void addPrefillLayer(PrefillStep &step, uint32_t index) const {
    const Glm5LayerWeights &layer = weights_.layers[index];
    const ops::Linear &linear = this->linear(step);
    std::visit(
        [&](const auto &mixer) {
          using Mixer = std::remove_cvref_t<decltype(mixer)>;
          const ops::Projection &first = firstProjection(mixer);
          ops::PreparedInput normalized =
              addMix(step, layer.mixerMhc, layer.inputNorm, linear.plan(first, step.rows).input());
          if constexpr (std::is_same_v<Mixer, Glm5KdaWeights>)
            addPrefillKda(step, mixer, std::move(normalized));
          else
            addDsa(step, mixer, std::move(normalized));
        },
        layer.mixer);
    if (const ops::BlockMoeWeights *block = qwenMoeBlock(layer)) {
      // A MoE block: the mix's norm routes the rows, the routed work and the
      // post join in addPrefillExperts after the layer's experts load.
      ops::PreparedInput normalized = addMix(step, layer.ffnMhc, layer.ffnNorm, ops::LinearInput::Plain);
      (void)normalized;
      step.ffn.input = step.buffers.normalized;
      ops::MoE::addRouting(step.graph, step.ffn, *block, *step.moe);
    } else {
      // A leading layer's dense SwiGLU into the branch its post joins.
      const ops::SwiGluProjections ffn = *denseFfn(layer);
      ops::PreparedInput normalized =
          addMix(step, layer.ffnMhc, layer.ffnNorm, linear.swiGluInput(ffn, step.outputRows(), step.rows));
      linear.addSwiGlu(step.graph, ffn, step.buffers.ffn(), step.scratch.zeros, step.scratch.branch,
                       step.outputRows(), step.rows, std::move(normalized));
    }
  }
  [[nodiscard]] const ops::BlockMoeWeights *moe(uint32_t index) const { return qwenMoeBlock(weights_.layers[index]); }
  void addPrefillExperts(PrefillStep &step, uint32_t index) const {
    const GlmScratch &h = step.scratch;
    if (const ops::BlockMoeWeights *block = qwenMoeBlock(weights_.layers[index]))
      ops::MoE::addRouted(step.graph, step.ffn, *block, *step.moe);
    // The FFN's output joins the streams through its mix's post gates.
    ops::GlmMhc::addPost(step.graph, h.streams, h.branch, h.gates, mhcShape(geometry_), step.rows);
    // The draft reads the mean of the layer's output streams of the layers it
    // captures.
    if (const auto slot = geometry_.captureSlot(index)) {
      if (step.decode) {
        addStreamCapture(step.graph, geometry_, *slot, h.streams, step.decode->capturedTargetHidden, 0, step.rows);
        return;
      }
      forEachPrefillCapture(step, index, [&](uint32_t slot, uint32_t source, uint32_t destination, uint32_t rows) {
        addStreamCapture(step.graph, geometry_, slot,
                         rowsOf<float>(h.streams, source, rows, geometry_.streamWidth()), step.buffers.captured,
                         destination, rows);
      });
    }
  }
  [[nodiscard]] metal::MetalBuffer addPrefillEnd(PrefillStep &step) const {
    const GlmScratch &h = step.scratch;
    const ops::Linear &linear = this->linear(step);
    // The streams' mean through the final norm is the head's input.
    ops::HyperConnection::addStreamMean(step.graph, h.streams, h.mixed, {0, geometry_.hiddenSize, 0},
                                        hyperShape(geometry_), step.rows);
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      const ops::PreparedInput prepared =
          ops::Normalization::addRms(step.graph, h.mixed, weights_.finalNorm, d->finalHidden, geometry_.hiddenSize,
                                     step.rows, step.buffers.linearScratch, headInput(linear, step.rows));
      addHead(step.graph, linear, d->finalHidden, d->logits, step.rows, step.buffers.linearScratch, prepared);
      return d->finalHidden;
    }
    ops::Normalization::addRms(step.graph, h.mixed, weights_.finalNorm, step.buffers.hidden[1], geometry_.hiddenSize,
                               step.rows);
    return step.buffers.hidden[1];
  }

  // The first projection of a layer's mixer, which reads the mix's normed rows.
  static const ops::Projection &firstProjection(const Glm5KdaWeights &mixer) { return mixer.queries; }
  static const ops::Projection &firstProjection(const Glm5DsaWeights &mixer) { return mixer.queryDown; }

  // A mix of the streams through `mhc`: the flat rows of all of a row's stream
  // values, the fn float projection of the mix coefficients, the Sinkhorn
  // gates, and the RMS norm `norm` of the pre-mixed rows into the normed rows
  // the block's first plan reads (`input`, returned). The gates stay in the
  // step's scratch for the block's post.
  [[nodiscard]] ops::PreparedInput addMix(PrefillStep &step, const Glm5MhcWeights &mhc,
                                          const ops::NormWeights &norm, ops::LinearInput input) const {
    const GlmScratch &h = step.scratch;
    const uint32_t rows = step.rows;
    const ops::GlmMhcShape shape = mhcShape(geometry_);
    ops::GlmMhc::addFlatten(step.graph, h.streams, h.flat, shape, rows);
    const auto &segments = mhc.fn.blocks().segments;
    if (segments.size() != 1 || !segments.front().isFloat())
      throw std::invalid_argument("the mHC fn projection is a single float segment");
    ops::addGgufFloat(step.graph, h.flat, segments.front(), h.mixes, rows, geometry_.mhcMixDimension, 0,
                      ops::FloatOutput::Float32,
                      this->linear(step).ggufFloatTile(rows, geometry_.mhcMixDimension, segments.front().formatId));
    ops::GlmMhc::addGates(step.graph, {h.streams, h.mixes, mhc.scale, mhc.base, h.mixed, h.gates}, shape, rows);
    return ops::Normalization::addRms(step.graph, h.mixed, norm, step.buffers.normalized, geometry_.hiddenSize, rows,
                                      step.buffers.linearScratch, input);
  }

  // A KDA layer's mixer: its separate q, k, v, beta and low-rank forget and
  // gate projections packed into the slices the KDA kernels read (the conv
  // part's q, k and v, then gateUp, beta and forgetUp of packedGdnWidth),
  // ops::Kda's scan of them into its hidden rows, and the output projection
  // into the branch the mix's post joins to the streams.
  void addPrefillKda(PrefillStep &step, const Glm5KdaWeights &mixer, ops::PreparedInput normalized) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    const GlmScratch &h = step.scratch;
    const ops::Linear &linear = this->linear(step);
    const ops::KdaShape shape = kdaShape(geometry_);
    const uint32_t layer = step.gdnLayer++;
    const uint32_t rows = step.rows;
    const uint32_t keyWidth = geometry_.gdnKeyWidth();
    const uint32_t valueWidth = geometry_.gdnValueHeads * geometry_.gdnHeadDimension;
    const ops::LinearPlan outputPlan = linear.plan(mixer.outputProjection, rows);
    // The projections' rows packed at the slices the kernels read: the conv
    // part's q, k and v, then gateUp, beta and forgetUp.
    const auto pack = [&](const metal::MetalBuffer &source, uint32_t width, uint32_t column) {
      ops::RowCopy::add(step.graph, source, {0, width, 0}, b.gdnPacked, {0, geometry_.packedGdnWidth, column}, rows,
                        width);
    };
    linear.add(step.graph, {.input = b.normalized, .output = b.gdnQueries, .scratch = b.linearScratch,
                            .prepared = std::move(normalized)},
               mixer.queries, linear.plan(mixer.queries, rows));
    linear.add(step.graph, {.input = b.normalized, .output = b.gdnKeys, .scratch = b.linearScratch}, mixer.keys,
               linear.plan(mixer.keys, rows));
    linear.add(step.graph, {.input = b.normalized, .output = b.gdnValues, .scratch = b.linearScratch}, mixer.values,
               linear.plan(mixer.values, rows));
    linear.add(step.graph, {.input = b.normalized, .output = h.kdaBeta, .scratch = b.linearScratch}, mixer.beta,
               linear.plan(mixer.beta, rows));
    linear.add(step.graph, {.input = b.normalized, .output = h.lowDown, .scratch = b.linearScratch}, mixer.gateDown,
               linear.plan(mixer.gateDown, rows));
    linear.add(step.graph, {.input = h.lowDown, .output = h.kdaZ, .scratch = b.linearScratch}, mixer.gateUp,
               linear.plan(mixer.gateUp, rows));
    linear.add(step.graph, {.input = b.normalized, .output = h.lowDown, .scratch = b.linearScratch},
               mixer.forgetDown, linear.plan(mixer.forgetDown, rows));
    linear.add(step.graph, {.input = h.lowDown, .output = h.kdaF, .scratch = b.linearScratch}, mixer.forgetUp,
               linear.plan(mixer.forgetUp, rows));
    pack(b.gdnQueries, keyWidth, 0);
    pack(b.gdnKeys, keyWidth, keyWidth);
    pack(b.gdnValues, valueWidth, 2 * keyWidth);
    pack(h.kdaZ, valueWidth, geometry_.convolutionDimension);
    pack(h.kdaBeta, geometry_.gdnValueHeads, geometry_.convolutionDimension + valueWidth);
    pack(h.kdaF, valueWidth, geometry_.convolutionDimension + valueWidth + geometry_.gdnValueHeads);
    ops::PreparedInput hidden;
    if (const QwenTargetDecodeBuffers *d = step.decode) {
      hidden = ops::Kda::addDecode(
          step.graph,
          {b.gdnPacked, mixer.convolution, std::span(d->currentGdnStates).first(d->step.lanes),
           std::span(d->nextGdnStates).first(d->step.lanes), d->gdnTape,
           std::span(d->gdnTapeLanes).first(d->step.lanes), b.laneRows, rows, d->step.laneCap, mixer.decay,
           mixer.timeBias, mixer.mixerNorm, b.gdnHidden, d->tree, b.linearScratch},
          shape, layer, geometry_.stateLayout.strides(), ops::GdnHeadOrder::Grouped, outputPlan.input());
    } else {
      for (const QwenTargetPrefillSequence &sequence : step.sequences) {
        const auto u16 = [&](const metal::MetalBuffer &buffer, uint32_t width) {
          return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
        };
        std::vector<ops::GdnPrefillCapture> captures;
        captures.reserve(sequence.stateCaptures.size() + 1);
        for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
          captures.push_back({capture.row, capture.convolution[layer], capture.recurrent[layer]});
        if (!sequence.endCodes.empty()) captures.push_back({sequence.rows, {}, sequence.endCodes[layer]});
        ops::Kda::addPrefill(
            step.graph, backend_,
            {u16(b.gdnPacked, geometry_.packedGdnWidth), mixer.convolution, sequence.convolutionIn[layer],
             sequence.convolutionOut[layer], u16(b.gdnQueries, keyWidth), u16(b.gdnKeys, keyWidth),
             u16(b.gdnValues, valueWidth), mixer.decay, mixer.timeBias,
             rowsOf<float>(h.kdaDecay, sequence.rowBegin, sequence.rows, valueWidth),
             u16(b.gdnBeta, geometry_.gdnValueHeads), sequence.recurrentIn[layer], sequence.recurrentOut[layer],
             u16(b.recurrent, valueWidth), mixer.mixerNorm, u16(b.gdnHidden, valueWidth)},
            shape, sequence.rows, geometry_.stateLayout.format, ops::GdnHeadOrder::Grouped, captures,
            geometry_.stateLayout.cachedCodes);
      }
    }
    linear.add(step.graph,
               {.input = b.gdnHidden, .output = h.branch, .scratch = b.linearScratch, .prepared = std::move(hidden)},
               mixer.outputProjection, outputPlan);
    ops::GlmMhc::addPost(step.graph, h.streams, h.branch, h.gates, mhcShape(geometry_), rows);
  }

  // A DSA layer's attention: the q LoRA (down, its norm, up) absorbed per head
  // into the latent's width, the latent KV stored token-major, the DSA
  // indexer's pool of the rows' blocks and their selection, the sparse
  // attention over the selected blocks, the per-head V expansion, and the
  // output projection into the branch the mix's post joins to the streams.
  void addDsa(PrefillStep &step, const Glm5DsaWeights &mixer, ops::PreparedInput normalized) const {
    const QwenTargetPrefillBuffers &b = step.buffers;
    const GlmScratch &h = step.scratch;
    const ops::Linear &linear = this->linear(step);
    const uint32_t layer = step.attentionLayer++;
    const uint32_t rows = step.rows;
    const std::span<const kv::ChunkedPrefillParams> sequences = step.attentionSequences();
    const ops::AttentionRows attentionRows{b.laneRows, rows,
                                           step.decode ? step.decode->tree : metal::MetalBuffer{}};
    const std::span<const metal::MetalBuffer> pageTables =
        std::span(step.pageTables[geometry_.kvLayout.blockPage(layer)]).first(sequences.size());
    // The q LoRA and the latent of the normalized rows; the indexer scores
    // them and the q LoRA.
    linear.add(step.graph, {.input = b.normalized, .output = h.qDown, .scratch = b.linearScratch,
                            .prepared = std::move(normalized)},
               mixer.queryDown, linear.plan(mixer.queryDown, rows));
    linear.add(step.graph, {.input = b.normalized, .output = h.kvDown, .scratch = b.linearScratch}, mixer.kvLatent,
               linear.plan(mixer.kvLatent, rows));
    const ops::PreparedInput qNormed =
        ops::Normalization::addRms(step.graph, h.qDown, mixer.queryDownNorm, h.qrNorm, geometry_.qLoraRank, rows,
                                   b.linearScratch, linear.plan(mixer.queryUp, rows).input());
    ops::Normalization::addRms(step.graph, h.kvDown, mixer.kvLatentNorm, h.latent, geometry_.kvLoraRank, rows);
    const std::array<ops::FloatProjection, 3> indexer{
        floatProjection(linear, mixer.indexer.key, h.indexerKey, rows),
        floatProjection(linear, mixer.indexer.scores, h.dsaWeights, rows),
        floatProjection(linear, mixer.indexer.compressorGate, h.indexerGate, rows)};
    ops::addGgufFloat(step.graph, b.normalized, indexer, rows, ops::FloatOutput::Float32);
    const std::array<ops::FloatProjection, 1> query{
        floatProjection(linear, mixer.indexer.query, h.indexerQuery, rows)};
    ops::addGgufFloat(step.graph, h.qrNorm, query, rows, ops::FloatOutput::Float32);
    // The indexer's rows of the layer (a decode step's of every layer, which
    // its commit reads), its pool and selection, and the latent store.
    const metal::MetalBuffer keys = step.decode ? rowsOf<uint16_t>(h.dsaKeys, layer * h.keyLayerRows, rows,
                                                                   GLM_DSA_DIMENSION)
                                                : h.dsaKeys;
    const metal::MetalBuffer gates = step.decode ? rowsOf<float>(h.dsaGates, layer * h.keyLayerRows, rows,
                                                                 GLM_DSA_DIMENSION)
                                                 : h.dsaGates;
    ops::GlmDsa::addProject(step.graph, h.indexerQuery, h.indexerKey, h.indexerGate, mixer.indexer.keyNorm,
                            mixer.indexer.keyNormBias, h.dsaQueries, keys, gates, b.laneRows,
                            step.decode ? ops::LayoutRows{step.decode->step.lanes, rows, step.decode->step.laneCap}
                                        : promptRows(step.sequences, rows));
    ops::GlmMla::addKvStore(step.graph, h.latent, step.kvLayers[layer], pageTables, sequences, attentionRows,
                            geometry_.kvLayout);
    linear.add(step.graph, {.input = h.qrNorm, .output = h.queryMla, .scratch = b.linearScratch,
                            .prepared = qNormed},
               mixer.queryUp, linear.plan(mixer.queryUp, rows));
    ops::GlmMla::addAbsorb(step.graph, h.queryMla, nativeRows(mixer.keysExpand), b.fullQueries, sequences,
                           attentionRows, geometry_.kvLayout);
    const std::vector<ops::AttentionBlocks> blocks = step.decode ? addDecodeDsa(step, mixer, keys, gates)
                                                                 : addPrefillDsa(step, mixer, keys, gates);
    std::array<ops::AttentionHistory, ExecutionLimits::maximumBatchWidth> histories{};
    if (step.decode) {
      std::array<ops::AttentionBlocks, ExecutionLimits::maximumBatchWidth> attended{};
      std::copy(blocks.begin(), blocks.end(), attended.begin());
      // The lists' located blocks resolve from spilled history pages, which
      // the stores into the step's own slots do not touch.
      if (step.spilled.active()) {
        if (blocks.empty() || !blocks.front().stride)
          throw std::logic_error("a decode step over spilled K/V attends without block lists");
        ops::AttentionBlocks command = blocks.front();
        command.list = 0;
        const ops::AttentionBlocks located =
            step.spilled.verify(step.graph, layer, command, step.attention->sequences().front().tiles());
        for (size_t index = 0; index < blocks.size(); ++index) {
          attended[index] = located;
          attended[index].list = blocks[index].list;
        }
      }
      for (size_t index = 0; index < sequences.size(); ++index)
        histories[index] = {step.kvLayers[layer], pageTables[index], attended[index]};
    } else {
      for (size_t index = 0; index < step.sequences.size(); ++index) {
        const QwenTargetPrefillSequence &sequence = step.sequences[index];
        const uint32_t firstPage = sequence.chunk.committed_tokens / kv::kPageTokens;
        const PrefillKv history =
            step.spilled.prefill(step.graph, layer, sequence.lane, firstPage,
                                 kv::chunkedPrefillRequiredPages(sequence.chunk) - firstPage,
                                 {pageTables[index], step.kvLayers[layer]});
        histories[index] = {history.kv, history.table, blocks.empty() ? ops::AttentionBlocks{} : blocks[index]};
      }
    }
    ops::PagedAttention::addAttention(step.graph, *step.attention, b.fullQueries, b.attentionPartials,
                                      b.attentionStatistics, sequences,
                                      std::span(histories).first(sequences.size()), attentionRows,
                                      {b.fullPacked, b.attentionHidden, ops::AttentionOutput::Every,
                                       b.linearScratch, ops::LinearInput::Plain});
    ops::GlmMla::addExpand(step.graph, b.attentionHidden, nativeRows(mixer.valuesExpand), h.expanded, rows);
    linear.add(step.graph, {.input = h.expanded, .output = h.branch, .scratch = b.linearScratch},
               mixer.outputProjection, linear.plan(mixer.outputProjection, rows));
    ops::GlmMhc::addPost(step.graph, h.streams, h.branch, h.gates, mhcShape(geometry_), rows);
  }

  // A prompt chunk's DSA: every sequence's blocks its rows complete into its
  // index and its pending keys and gates after them, and those of any state
  // captured inside them; a sequence whose rows attend sparsely then selects
  // their blocks, its lists after those of the sequences before it.
  [[nodiscard]] std::vector<ops::AttentionBlocks> addPrefillDsa(PrefillStep &step, const Glm5DsaWeights &mixer,
                                                                metal::MetalBuffer keys,
                                                                metal::MetalBuffer gates) const {
    const GlmScratch &h = step.scratch;
    const uint32_t layer = step.attentionLayer - 1, topBlocks = weights_.layout.indexerTopBlocks;
    const auto u16Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                             uint32_t width) {
      return rowsOf<uint16_t>(buffer, sequence.rowBegin, sequence.rows, width);
    };
    const auto f32Rows = [&](const metal::MetalBuffer &buffer, const QwenTargetPrefillSequence &sequence,
                             uint32_t width) {
      return rowsOf<float>(buffer, sequence.rowBegin, sequence.rows, width);
    };
    const auto dsaRows = [&](const QwenTargetPrefillSequence &sequence) {
      return ops::IndexerSequence{sequence.rows,
                                  static_cast<uint32_t>(sequence.chunk.committed_tokens),
                                  sequence.indexTable,
                                  step.indexOffsets[layer],
                                  topBlocks,
                                  h.maskWords,
                                  h.scoreStride};
    };
    std::vector<ops::AttentionBlocks> blocks(step.sequences.size());
    std::vector<ops::BlockListRows> sparseRows;
    uint32_t lists = 0;
    for (size_t index = 0; index < step.sequences.size(); ++index) {
      const QwenTargetPrefillSequence &sequence = step.sequences[index];
      const metal::MetalBuffer sequenceKeys = u16Rows(keys, sequence, GLM_DSA_DIMENSION);
      const metal::MetalBuffer sequenceGates = f32Rows(gates, sequence, GLM_DSA_DIMENSION);
      const metal::MetalBuffer pending = steps_.dsaPending(sequence.auxiliaryIn, layer);
      const ops::IndexerSequence rows = dsaRows(sequence);
      ops::GlmDsa::addPool(step.graph, {step.blocks[index].records, step.blocks[index].count, sequenceKeys, pending},
                           sequenceGates, mixer.indexer.compressorEncoding, rows);
      ops::GlmDsa::addPending(step.graph, sequenceKeys, sequenceGates, pending,
                              steps_.dsaPending(sequence.auxiliaryOut, layer), rows.firstPosition, sequence.rows);
      for (const QwenTargetStateCapture &capture : sequence.stateCaptures)
        ops::GlmDsa::addPending(step.graph, sequenceKeys, sequenceGates, pending,
                                steps_.dsaPending(capture.auxiliary, layer), rows.firstPosition, capture.row);
      if (!ops::GlmDsa::sparse(rows.firstPosition, sequence.rows, topBlocks)) continue;
      ops::GlmDsa::addSelect(step.graph, u16Rows(h.dsaQueries, sequence, kQueryWidth),
                             f32Rows(h.dsaWeights, sequence, GLM_DSA_HEADS), h.dsaScores, h.scoreRows,
                             rowsOf<uint32_t>(h.dsaMask, sequence.rowBegin, sequence.rows, h.maskWords), rows);
      blocks[index] = {h.dsaLists, h.dsaListCounts, h.listStride, lists};
      sparseRows.push_back({static_cast<uint32_t>(index), sequence.rows, rows.firstPosition, lists});
      lists += step.attention->sequences()[index].tiles();
    }
    if (!sparseRows.empty())
      ops::PagedAttention::addBlockLists(step.graph, h.dsaMask, h.maskWords, sparseRows,
                                         {step.buffers.laneRows, step.rows},
                                         {h.dsaLists, h.dsaListCounts, h.listStride, 0});
    return blocks;
  }

  // Every lane's DSA in one dispatch of each kernel, over its rows as the step
  // lays them out on the device: a row that completes a block keeps the block,
  // pooled from its path, as its block key, and a lane's rows select from the
  // blocks complete before its anchor and their paths' block keys. Once a
  // lane's rows attend sparsely, every lane's attends through its list: a
  // lane's rows that keep every block select them all.
  [[nodiscard]] std::vector<ops::AttentionBlocks> addDecodeDsa(PrefillStep &step, const Glm5DsaWeights &mixer,
                                                               metal::MetalBuffer keys,
                                                               metal::MetalBuffer gates) const {
    const QwenTargetDecodeBuffers &d = *step.decode;
    const GlmScratch &h = step.scratch;
    const uint32_t layer = step.attentionLayer - 1, topBlocks = weights_.layout.indexerTopBlocks;
    const uint32_t lanes = d.step.lanes, laneCap = d.step.laneCap;
    std::array<uint32_t, ExecutionLimits::maximumBatchWidth> firstPositions{};
    std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> indexTables;
    bool sparse = false;
    for (uint32_t lane = 0; lane < lanes; ++lane) {
      firstPositions[lane] = step.chunks[lane].committed_tokens;
      indexTables[lane] = step.sequences[lane].indexTable;
      sparse = sparse || ops::GlmDsa::sparse(firstPositions[lane], laneCap, topBlocks);
    }
    const ops::IndexerTreeRows tree{step.buffers.laneRows,
                                    d.tree,
                                    step.rows,
                                    laneCap,
                                    std::span(firstPositions).first(lanes),
                                    {std::span(indexTables).first(lanes), step.indexOffsets[layer]},
                                    topBlocks,
                                    h.maskWords,
                                    h.scoreStride};
    const metal::MetalBuffer queries = rowsOf<uint16_t>(h.dsaQueries, 0, step.rows, kQueryWidth);
    const metal::MetalBuffer weights = rowsOf<float>(h.dsaWeights, 0, step.rows, GLM_DSA_HEADS);
    // The layer's block keys, which the commit reads after the last layer, and
    // each lane's pending keys and gates before the step.
    const metal::MetalBuffer blockKeys = rowsOf<uint16_t>(h.dsaBlockKeys, layer * h.keyLayerRows, step.rows,
                                                          GLM_DSA_DIMENSION);
    std::array<metal::MetalBuffer, ExecutionLimits::maximumBatchWidth> pending;
    for (uint32_t lane = 0; lane < lanes; ++lane)
      pending[lane] = steps_.dsaPending(step.sequences[lane].auxiliaryIn, layer);
    ops::GlmDsa::addTreePool(step.graph,
                             {step.laneBlocks.records, std::span(step.laneBlocks.counts).first(lanes),
                              step.laneBlocks.laneRecords, keys, std::span(pending).first(lanes)},
                             gates, blockKeys, mixer.indexer.compressorEncoding, tree);
    if (!sparse) return std::vector<ops::AttentionBlocks>(lanes, {h.dsaLists, h.dsaListCounts, 0, 0});
    const metal::MetalBuffer rowMasks = rowsOf<uint32_t>(h.dsaRowMasks, 0, step.rows, 1);
    const ops::AttentionBlocks lists{h.dsaLists, h.dsaListCounts, h.listStride, 0, {}, {}, rowMasks};
    ops::GlmDsa::addTreeSelect(step.graph, queries, weights, blockKeys, h.dsaScores,
                               rowsOf<uint32_t>(h.dsaMask, 0, step.rows, h.maskWords), rowMasks, tree);
    // A lane's tiles at the lane cap take their lists after the lanes before
    // it, as a prompt chunk's sequences' do, a tile past its rows an empty one.
    std::array<ops::BlockListRows, ExecutionLimits::maximumBatchWidth> laneLists{};
    std::vector<ops::AttentionBlocks> blocks(lanes, lists);
    for (uint32_t lane = 0, list = 0; lane < lanes; ++lane) {
      laneLists[lane] = {lane, laneCap, firstPositions[lane], list};
      blocks[lane].list = list;
      list += step.attention->sequences()[lane].tiles();
    }
    ops::PagedAttention::addBlockLists(step.graph, h.dsaMask, h.maskWords, std::span(laneLists).first(lanes),
                                       {step.buffers.laneRows, step.rows}, lists);
    return blocks;
  }

  const Glm5NextWeights &weights_;
  // The step scratch and the inputs the target makes of a step's tokens.
  GlmSteps steps_;
};

std::unique_ptr<QwenTarget> makeQwenTarget(const Glm5NextWeights &weights, const QwenTargetGeometry &geometry,
                                           metal::MetalBackend &backend, const ops::ExecutionPlans &operators,
                                           uint32_t prefillChunks) {
  return std::make_unique<Glm5NextTarget>(weights, geometry, backend, operators, prefillChunks);
}

QwenTargetScratchBytes qwenTargetScratchBytes(const Glm5NextLayout &, const QwenTargetGeometry &geometry,
                                              uint32_t prefillChunks, uint64_t) {
  return GlmSteps::scratchBytes(geometry, prefillChunks);
}

} // namespace splash::model
