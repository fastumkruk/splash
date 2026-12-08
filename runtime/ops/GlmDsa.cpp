#include "ops/GlmDsa.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace splash::ops {

// The kernels bind each lane's buffers, eight (metal/kernels/common/lane_bindings.h).
static_assert(SPLASH_MAXIMUM_BATCH_WIDTH == 8, "the lane bindings name eight lanes");

namespace {

constexpr uint64_t kKeyBytes = GLM_DSA_DIMENSION * sizeof(uint16_t);
constexpr uint64_t kGateBytes = GLM_DSA_DIMENSION * sizeof(float);
constexpr uint64_t kQueryBytes = GLM_DSA_HEADS * GLM_DSA_DIMENSION * sizeof(uint16_t);
constexpr uint64_t kPendingBytes = GLM_DSA_PENDING_BYTES;

} // namespace

void GlmDsa::addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                        metal::MetalBuffer gate, const NormWeights &keyNorm, metal::MetalBuffer keyBias,
                        metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer gates,
                        metal::MetalBuffer layout, const LayoutRows &rows) {
  requireLayoutRows(rows);
  if (!keyNorm.float32) throw std::invalid_argument("the DSA key norm is not F32");
  const uint64_t count = rows.rows;
  requireBytes(query, count * GLM_DSA_HEADS * GLM_DSA_DIMENSION * sizeof(float), "DSA query");
  requireBytes(key, count * GLM_DSA_DIMENSION * sizeof(float), "DSA key");
  requireBytes(gate, count * GLM_DSA_DIMENSION * sizeof(float), "DSA gate");
  requireBytes(keyNorm.buffer, GLM_DSA_DIMENSION * sizeof(float), "DSA key norm");
  requireBytes(keyBias, GLM_DSA_DIMENSION * sizeof(float), "DSA key norm bias");
  requireBytes(queries, count * kQueryBytes, "DSA queries");
  requireBytes(keys, count * kKeyBytes, "DSA keys");
  requireBytes(gates, count * kGateBytes, "DSA gates");
  requireBytes(layout, uint64_t{rows.sequences} * sizeof(SplashLaneRows), "DSA layout");
  graph.add("glm_dsa_project",
            {std::move(query), std::move(key), std::move(gate), keyNorm.buffer, std::move(keyBias),
             std::move(queries), std::move(keys), std::move(gates), std::move(layout)},
            BlockIndexerProjectParams{.sequences = rows.sequences, .rows = rows.rows},
            {rows.bound, GLM_DSA_HEADS + 1, rows.sequences}, {GLM_DSA_DIMENSION, 1, 1});
}

void GlmDsa::addPool(metal::CommandGraph &graph, const IndexerSequenceBlocks &blocks, metal::MetalBuffer gates,
                     metal::MetalBuffer encoding, const IndexerSequence &sequence) {
  if (!sequence.rows) throw std::invalid_argument("invalid DSA sequence");
  // A sequence's rows complete at most the blocks its last row ends, the
  // first of them reaching back into its pending keys.
  if (blocks.count > completeBlocks(sequence.firstPosition, sequence.rows) -
                         sequence.firstPosition / GLM_DSA_BLOCK)
    throw std::invalid_argument("a DSA sequence's blocks are not its rows'");
  if (!blocks.count) return;
  requireBytes(blocks.records, uint64_t{blocks.count} * sizeof(BlockIndexerBlock), "DSA block");
  requireBytes(blocks.pending, kPendingBytes, "DSA pending keys");
  requireBytes(blocks.keys, uint64_t{sequence.rows} * kKeyBytes, "DSA keys");
  requireBytes(gates, uint64_t{sequence.rows} * kGateBytes, "DSA gates");
  requireBytes(encoding, uint64_t{GLM_DSA_BLOCK} * kGateBytes, "DSA compressor encoding");
  BlockIndexerSequenceParams params{.first_position = sequence.firstPosition,
                                    .rows = sequence.rows,
                                    .blocks = blocks.count,
                                    .row_offset = 0,
                                    .top_blocks = sequence.topBlocks,
                                    .mask_words = sequence.maskWords,
                                    .score_stride = sequence.scoreStride,
                                    .index_offset = sequence.indexOffset,
                                    .rope_scale = 0.0F};
  graph.add("glm_dsa_pool",
            {blocks.records, blocks.keys, std::move(gates), blocks.pending, std::move(encoding),
             sequence.indexTable},
            params, {blocks.count, 1, 1}, {GLM_DSA_DIMENSION, 1, 1});
}

void GlmDsa::addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer weights,
                       metal::MetalBuffer scores, uint32_t scoreRows, metal::MetalBuffer mask,
                       const IndexerSequence &sequence) {
  if (!sequence.rows) throw std::invalid_argument("invalid DSA sequence");
  if (!scoreRows || !sequence.topBlocks || !sequence.maskWords) throw std::invalid_argument("invalid DSA selection");
  const auto blocks = static_cast<uint32_t>(completeBlocks(sequence.firstPosition, sequence.rows));
  // A row's scores hold each complete block before it, and its bitmap those
  // and its tail block: the kernels write no further.
  if (sequence.scoreStride < blocks || uint64_t{sequence.maskWords} * 32 <= blocks)
    throw std::invalid_argument("DSA scores or bitmaps narrower than the rows' history");
  requireBytes(queries, uint64_t{sequence.rows} * kQueryBytes, "DSA queries");
  requireBytes(weights, uint64_t{sequence.rows} * GLM_DSA_HEADS * sizeof(float), "DSA score weights");
  requireBytes(scores, uint64_t{std::min(scoreRows, sequence.rows)} * sequence.scoreStride * sizeof(float),
               "DSA score");
  requireBytes(mask, uint64_t{sequence.rows} * sequence.maskWords * sizeof(uint32_t), "DSA bitmap");
  BlockIndexerSequenceParams params{.first_position = sequence.firstPosition,
                                    .rows = sequence.rows,
                                    .blocks = 0,
                                    .row_offset = 0,
                                    .top_blocks = sequence.topBlocks,
                                    .mask_words = sequence.maskWords,
                                    .score_stride = sequence.scoreStride,
                                    .index_offset = sequence.indexOffset,
                                    .rope_scale = 0.0F};
  // The rows in batches of the scratch's rows.
  for (uint32_t offset = 0; offset < sequence.rows; offset += scoreRows) {
    params.row_offset = offset;
    params.rows = std::min(scoreRows, sequence.rows - offset);
    graph.add("glm_dsa_score", {queries, weights, sequence.indexTable, scores}, params,
              {(blocks + GLM_DSA_SCORE_BLOCKS - 1) / GLM_DSA_SCORE_BLOCKS,
               (params.rows + GLM_DSA_SCORE_ROWS - 1) / GLM_DSA_SCORE_ROWS, 1},
              {GLM_DSA_SCORE_THREADS, 1, 1});
    graph.add("glm_dsa_select", {scores, mask}, params, {params.rows, 1, 1},
              {GLM_DSA_SELECT_THREADS, 1, 1});
  }
}

void GlmDsa::addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer gates,
                         metal::MetalBuffer blockKeys, metal::MetalBuffer encoding, const IndexerTreeRows &rows) {
  if (!rows.laneRows || !rows.tree || !rows.rows || !rows.laneCap || rows.laneCap > SPLASH_TARGET_VERIFY_ROWS ||
      rows.anchors.empty() || rows.anchors.size() > SPLASH_MAXIMUM_BATCH_WIDTH ||
      rows.index.tables.size() != rows.anchors.size())
    throw std::invalid_argument("invalid DSA tree rows");
  const auto lanes = static_cast<uint32_t>(rows.anchors.size());
  requireBytes(rows.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "DSA lane rows");
  requireBytes(rows.tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "DSA tree rows");
  if (blocks.counts.size() != lanes || blocks.pending.size() != lanes || !blocks.laneRecords)
    throw std::invalid_argument("invalid DSA blocks");
  requireBytes(gates, uint64_t{rows.rows} * kGateBytes, "DSA gates");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "DSA block keys");
  requireBytes(encoding, uint64_t{GLM_DSA_BLOCK} * kGateBytes, "DSA compressor encoding");
  BlockIndexerTreeParams params{.lanes = lanes,
                                .first_position = {},
                                .counts = {},
                                .lane_records = blocks.laneRecords,
                                .top_blocks = rows.topBlocks,
                                .mask_words = rows.maskWords,
                                .score_stride = rows.scoreStride,
                                .index_offset = rows.index.offset,
                                .rope_scale = 0.0F};
  std::ranges::copy(rows.anchors, std::begin(params.first_position));
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    // A lane's records hold every block a path of its most rows may
    // complete, from its anchor's block on.
    const uint32_t anchor = rows.anchors[lane], count = blocks.counts[lane];
    if (count > blocks.laneRecords || count < completeBlocks(anchor, rows.laneCap) - anchor / GLM_DSA_BLOCK)
      throw std::invalid_argument("a DSA lane's blocks are not its rows'");
    requireBytes(blocks.records, (uint64_t{blocks.laneRecords} * lane + count) * sizeof(BlockIndexerBlock),
                 "DSA block");
    requireBytes(blocks.pending[lane], kPendingBytes, "DSA pending keys");
    params.counts[lane] = count;
  }
  requireBytes(blocks.keys, uint64_t{rows.rows} * kKeyBytes, "DSA keys");
  const auto pending = laneBindings(blocks.pending);
  graph.add("glm_dsa_pool_tree",
            {blocks.records, blocks.keys, std::move(gates), rows.tree, rows.laneRows,
             pending[0], pending[1], pending[2], pending[3], pending[4], pending[5], pending[6], pending[7],
             std::move(encoding), std::move(blockKeys)},
            params, {rows.laneCap, lanes, 1}, {GLM_DSA_DIMENSION, 1, 1});
}

void GlmDsa::addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer weights,
                           metal::MetalBuffer blockKeys, metal::MetalBuffer scores, metal::MetalBuffer mask,
                           metal::MetalBuffer rowMasks, const IndexerTreeRows &rows) {
  if (!rows.laneRows || !rows.tree || !rows.rows || !rows.laneCap || rows.anchors.empty() ||
      rows.anchors.size() > SPLASH_MAXIMUM_BATCH_WIDTH || rows.index.tables.size() != rows.anchors.size())
    throw std::invalid_argument("invalid DSA tree rows");
  const auto lanes = static_cast<uint32_t>(rows.anchors.size());
  if (!rows.topBlocks || !rows.maskWords) throw std::invalid_argument("invalid DSA selection");
  // A row's scores hold each complete block before it, and its bitmap those,
  // its tail block and the blocks of its lane's slots up to its own: the
  // kernels write no further.
  uint32_t blocks = 0, history = 0;
  for (const uint32_t anchor : rows.anchors) {
    blocks = std::max(blocks, static_cast<uint32_t>(completeBlocks(anchor, rows.laneCap)));
    history = std::max(history, anchor / GLM_DSA_BLOCK);
  }
  if (rows.scoreStride < blocks || uint64_t{rows.maskWords} * 32 <= blocks)
    throw std::invalid_argument("DSA scores or bitmaps narrower than the rows' history");
  requireBytes(rows.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "DSA lane rows");
  requireBytes(rows.tree, uint64_t{rows.rows} * sizeof(SplashTreeRow), "DSA tree rows");
  requireBytes(queries, uint64_t{rows.rows} * kQueryBytes, "DSA queries");
  requireBytes(weights, uint64_t{rows.rows} * GLM_DSA_HEADS * sizeof(float), "DSA score weights");
  requireBytes(blockKeys, uint64_t{rows.rows} * kKeyBytes, "DSA block keys");
  requireBytes(scores, uint64_t{rows.rows} * rows.scoreStride * sizeof(float), "DSA score");
  requireBytes(mask, uint64_t{rows.rows} * rows.maskWords * sizeof(uint32_t), "DSA bitmap");
  requireBytes(rowMasks, uint64_t{rows.rows} * sizeof(uint32_t), "DSA row masks");
  BlockIndexerTreeParams params{.lanes = lanes,
                                .first_position = {},
                                .counts = {},
                                .lane_records = 0,
                                .top_blocks = rows.topBlocks,
                                .mask_words = rows.maskWords,
                                .score_stride = rows.scoreStride,
                                .index_offset = rows.index.offset,
                                .rope_scale = 0.0F};
  std::ranges::copy(rows.anchors, std::begin(params.first_position));
  const auto tables = laneBindings(rows.index.tables);
  // The history's tiles, then each row of tiles' last, the step's own blocks.
  graph.add("glm_dsa_score_tree",
            {std::move(queries), std::move(weights), std::move(blockKeys), rows.tree, rows.laneRows,
             tables[0], tables[1], tables[2], tables[3], tables[4], tables[5], tables[6], tables[7], scores},
            params,
            {(history + GLM_DSA_SCORE_BLOCKS - 1) / GLM_DSA_SCORE_BLOCKS + 1,
             (rows.laneCap + GLM_DSA_SCORE_ROWS - 1) / GLM_DSA_SCORE_ROWS, lanes},
            {GLM_DSA_SCORE_THREADS, 1, 1});
  graph.add("glm_dsa_select_tree", {scores, rows.tree, rows.laneRows, std::move(mask), std::move(rowMasks)},
            params, {rows.laneCap, lanes, 1}, {GLM_DSA_SELECT_THREADS, 1, 1});
}

void GlmDsa::addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer gates,
                        metal::MetalBuffer pendingIn, metal::MetalBuffer pendingOut, uint32_t firstPosition,
                        uint32_t retained) {
  requireBytes(keys, uint64_t{retained} * kKeyBytes, "DSA keys");
  requireBytes(gates, uint64_t{retained} * kGateBytes, "DSA gates");
  requireBytes(pendingIn, kPendingBytes, "DSA pending keys");
  requireBytes(pendingOut, kPendingBytes, "DSA pending keys");
  const BlockIndexerPendingParams params{.first_position = firstPosition, .retained = retained};
  graph.add("glm_dsa_pending", {std::move(keys), std::move(gates), std::move(pendingIn), std::move(pendingOut)},
            params, {1, 1, 1}, {GLM_DSA_DIMENSION, 1, 1});
}

namespace {

// The commit of each lane's accepted path (glm_dsa_commit), or with foldRows
// a fold of its first foldRows rows, which writes no index: addCommit's and
// addFold's dispatch.
void addPathCommit(metal::CommandGraph &graph, const IndexerCommit &commit, uint32_t gatesOffset,
                   uint32_t foldRows) {
  const auto lanes = static_cast<uint32_t>(commit.anchors.size());
  if (!commit.layers || !commit.layerRows || !lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH ||
      commit.pendingIn.size() != lanes || commit.pendingOut.size() != lanes ||
      commit.indexTables.size() != (foldRows ? 0 : lanes))
    throw std::invalid_argument("invalid DSA commit");
  const uint64_t keyBytes = uint64_t{commit.layers} * commit.layerRows * kKeyBytes;
  requireBytes(commit.keys, keyBytes, "DSA keys");
  requireBytes(commit.blockKeys, keyBytes, "DSA block keys");
  requireBytes(commit.paths, uint64_t{lanes} * sizeof(uint32_t), "DSA accepted paths");
  requireBytes(commit.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "DSA lane rows");
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(commit.pendingIn[lane], commit.layers * kPendingBytes, "DSA pending keys");
    requireBytes(commit.pendingOut[lane], commit.layers * kPendingBytes, "DSA pending keys");
  }
  GlmDsaCommitParams params{.lanes = lanes,
                            .layer_rows = commit.layerRows,
                            .index_layer_bytes = commit.indexLayerBytes,
                            .fold_rows = foldRows,
                            .gates_offset = gatesOffset,
                            .first_position = {}};
  std::ranges::copy(commit.anchors, std::begin(params.first_position));
  const auto in = laneBindings(commit.pendingIn), out = laneBindings(commit.pendingOut);
  // A fold binds the keys in place of the index tables, of which it reads
  // nothing.
  const auto tables = laneBindings(foldRows ? std::span(&commit.keys, 1) : commit.indexTables);
  static_assert(4 + 3 * SPLASH_MAXIMUM_BATCH_WIDTH <= metal::kInlineBufferBindings,
                "DSA commit bindings outgrow the inline binding capacity");
  graph.add("glm_dsa_commit",
            {commit.keys, commit.blockKeys, commit.paths, commit.laneRows,
             in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
             out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
             tables[0], tables[1], tables[2], tables[3], tables[4], tables[5], tables[6], tables[7]},
            params, {commit.layers, lanes, 1}, {GLM_DSA_DIMENSION, 1, 1});
}

} // namespace

void GlmDsa::addCommit(metal::CommandGraph &graph, const IndexerCommit &commit, uint32_t gatesOffset) {
  addPathCommit(graph, commit, gatesOffset, 0);
}

void GlmDsa::addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t gatesOffset,
                     uint32_t pathRows) {
  // A path is a row mask of a lane's rows, at most 32 of the step's.
  if (fold.anchors.size() != 1 || !pathRows || pathRows > 32) throw std::invalid_argument("invalid DSA fold");
  addPathCommit(graph, fold, gatesOffset, pathRows);
}

} // namespace splash::ops
