#pragma once

// Parameters of GLM-5.3-Flash's DSA indexer (kernels/shared/glm_dsa.metal,
// ops/GlmDsa.cpp), the block indexer of its MLA sparse attention: 32 query
// heads and one key head of 128 values, blocks of
// SPLASH_ATTENTION_BLOCK_TOKENS tokens as the QSA block indexer's
// (metal/abi/BlockIndexer.h), whose sequence, tree, pending and commit
// parameter layouts it reuses.
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/BlockIndexer.h"

// The DSA indexer's geometry: GLM_DSA_HEADS query heads of
// GLM_DSA_DIMENSION values score the pooled key of every complete block, and
// a row attends the top_blocks blocks it scores highest
// (glm_dsa_score/glm_dsa_select). A block's pooled key is the softmax
// mixture of its tokens' keys over the tokens' compressor gates and the
// block's positional encoding, without the QSA indexer's norm and RoPE
// (glm_dsa_pool). The score's per-head weights are the row's indexer
// projection, scaled by 1/sqrt(heads * dimension) in the kernel, and a score
// may be negative (a weight may be), so the kernels store it sign-mapped to
// an order-unsigned float (glm_dsa_score), which the 32-bit radix select
// restores (glm_dsa_select).
#define GLM_DSA_DIMENSION 128u
#define GLM_DSA_HEADS 32u
#define GLM_DSA_BLOCK BLOCK_INDEXER_BLOCK
#define GLM_DSA_PENDING BLOCK_INDEXER_PENDING
// The score kernel's tiles: GLM_DSA_SCORE_ROWS rows by
// GLM_DSA_SCORE_BLOCKS blocks, a threadgroup of GLM_DSA_SCORE_THREADS
// threads. One row's 32 heads a tile: the query tile, the keys and their
// products take 20 KiB of threadgroup memory.
#define GLM_DSA_SCORE_ROWS 1u
#define GLM_DSA_SCORE_BLOCKS 32u
#define GLM_DSA_SCORE_THREADS 256u
// The select kernel's threads, a threadgroup per row.
#define GLM_DSA_SELECT_THREADS 1024u

// One layer's pending keys and compressor gates of a lane's open block:
// GLM_DSA_PENDING rows of GLM_DSA_DIMENSION bf16 keys, then the rows' fp32
// gates. One buffer a lane, so the commit's bindings are the QSA indexer's.
#define GLM_DSA_PENDING_KEYS_BYTES (GLM_DSA_PENDING * GLM_DSA_DIMENSION * sizeof(uint16_t))
#define GLM_DSA_PENDING_GATES_OFFSET GLM_DSA_PENDING_KEYS_BYTES
#define GLM_DSA_PENDING_BYTES \
  (GLM_DSA_PENDING_KEYS_BYTES + GLM_DSA_PENDING * GLM_DSA_DIMENSION * sizeof(float))

// The commit after a verify accepted a path of each of `lanes` lanes' rows
// (glm_dsa_commit), as the block indexer's (BlockIndexerCommitParams) but for
// the keys' and gates' one buffer (the inline binding capacity's): the fp32
// gates follow the bf16 keys in it, `gates_offset` bytes in, and the
// parameters name no keys or gates of their own. A fold (fold_rows) writes
// the pending keys of the path's first fold_rows rows alone.
struct GlmDsaCommitParams {
  uint32_t lanes;
  uint32_t layer_rows;
  uint32_t index_layer_bytes;
  uint32_t fold_rows;
  uint32_t gates_offset;
  uint32_t first_position[SPLASH_MAXIMUM_BATCH_WIDTH];
};

static_assert(sizeof(GlmDsaCommitParams) == 20 + 4 * SPLASH_MAXIMUM_BATCH_WIDTH,
              "DSA commit parameters are the same size on both sides");

static_assert(GLM_DSA_DIMENSION == BLOCK_INDEXER_DIMENSION,
              "the DSA indexer shares the block indexer's key width");
