#pragma once

// GLM-5.3-Flash's DSA indexer (kernels/shared/glm_dsa.metal), the block
// indexer of its MLA sparse attention: as the QSA block indexer
// (ops/BlockIndexer.hpp), whose sequence, tree, pending and commit rows it
// reuses, but with LayerNorm'd keys, a per-token compressor gate kept beside
// every key, a softmax-gated pooled key without RoPE, and per-head score
// weights whose sign may flip a block's score (the kernels sign-map it, the
// select restores it with a 32-bit radix).

#include "metal/CommandGraph.hpp"
#include "metal/abi/GlmDsa.h"
#include "ops/BlockIndexer.hpp"
#include "ops/LaneRows.hpp"
#include "ops/Normalization.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

struct GlmDsa final {
  // The complete blocks of GLM_DSA_BLOCK tokens before the last of `rows`
  // rows from `firstPosition`, its own included, and whether any of them
  // attends sparsely: the block indexer's.
  [[nodiscard]] static constexpr uint64_t completeBlocks(uint64_t firstPosition, uint32_t rows) noexcept {
    return BlockIndexer::completeBlocks(firstPosition, rows);
  }
  [[nodiscard]] static bool sparse(uint32_t firstPosition, uint32_t rows, uint32_t topBlocks) noexcept {
    return BlockIndexer::sparse(firstPosition, rows, topBlocks);
  }
  // The indexer's fp32 projections' rows made device rows: the query heads
  // as bf16 [rows][GLM_DSA_HEADS][GLM_DSA_DIMENSION], the keys LayerNorm'd
  // with bias as bf16 [rows][GLM_DSA_DIMENSION] and their compressor gates
  // copied fp32 beside them, each in its packed row: one dispatch, whose
  // grid spans the sequences' bound (BlockIndexer::addProject's rows).
  static void addProject(metal::CommandGraph &graph, metal::MetalBuffer query, metal::MetalBuffer key,
                         metal::MetalBuffer gate, const NormWeights &keyNorm, metal::MetalBuffer keyBias,
                         metal::MetalBuffer queries, metal::MetalBuffer keys, metal::MetalBuffer gates,
                         metal::MetalBuffer layout, const LayoutRows &rows);
  // The pooled keys of the blocks a prompt sequence's rows complete, into its
  // index: the softmax-gated mixture of the tokens' keys over their gates
  // and the compressor's positional encoding (fp32 [block][dimension]).
  static void addPool(metal::CommandGraph &graph, const IndexerSequenceBlocks &blocks, metal::MetalBuffer gates,
                      metal::MetalBuffer encoding, const IndexerSequence &sequence);
  // A prompt sequence's rows' sign-mapped scores of their complete blocks'
  // pooled keys, weighted by the rows' fp32 score projections, and, from
  // them, their bitmaps, in batches of the score scratch's scoreRows rows.
  static void addSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer weights,
                        metal::MetalBuffer scores, uint32_t scoreRows, metal::MetalBuffer mask,
                        const IndexerSequence &sequence);
  // A verify step's pool: each of its rows that completes a block pools it
  // from its path into its block key (bf16 rows of GLM_DSA_DIMENSION, a row
  // per row of the step); none goes into the index.
  static void addTreePool(metal::CommandGraph &graph, const IndexerBlocks &blocks, metal::MetalBuffer gates,
                          metal::MetalBuffer blockKeys, metal::MetalBuffer encoding, const IndexerTreeRows &rows);
  // A verify step's scores and bitmaps (BlockIndexer::addTreeSelect's).
  static void addTreeSelect(metal::CommandGraph &graph, metal::MetalBuffer queries, metal::MetalBuffer weights,
                            metal::MetalBuffer blockKeys, metal::MetalBuffer scores, metal::MetalBuffer mask,
                            metal::MetalBuffer rowMasks, const IndexerTreeRows &rows);
  // A sequence's pending keys and gates of one layer after its first
  // `retained` rows from `firstPosition`, of which `keys` and `gates` hold
  // the rows': those of the block they leave open, from them and
  // `pendingIn`, the lane's pending keys and gates before them (one buffer
  // of GLM_DSA_PENDING_BYTES).
  static void addPending(metal::CommandGraph &graph, metal::MetalBuffer keys, metal::MetalBuffer gates,
                         metal::MetalBuffer pendingIn, metal::MetalBuffer pendingOut, uint32_t firstPosition,
                         uint32_t retained);
  // The commit after a verify accepted each lane's path: the block keys of
  // the blocks the path's rows complete into each layer's index, and the
  // lane's pending keys and gates of each layer after the path. The keys and
  // gates are one buffer: the fp32 gates follow the bf16 keys in it,
  // gatesOffset bytes in (the inline binding capacity's).
  static void addCommit(metal::CommandGraph &graph, const IndexerCommit &commit, uint32_t gatesOffset);
  // A decode capture's fold (BlockIndexer::addFold's), of one lane.
  static void addFold(metal::CommandGraph &graph, const IndexerCommit &fold, uint32_t gatesOffset,
                      uint32_t pathRows);
};

} // namespace splash::ops
