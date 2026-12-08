#include "metal/abi/GlmDsa.h"
#include "metal/abi/KernelABI.h"
#include "metal/abi/VerifyTree.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/rms_inverse.h"
#include "metal/kernels/common/verify_tree.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// GLM-5.3-Flash's DSA indexer (metal/abi/GlmDsa.h). As the QSA block
// indexer (kernels/shared/block_indexer.metal), past top_blocks complete
// blocks a row attends the blocks its indexer scores highest and the tokens
// of its open block; the kernels mirror that indexer's where they differ:
//  - the keys are LayerNorm'd (with bias) as the projection writes them
//    (glm_dsa_project), and the compressor gate of each token is kept beside
//    its key (fp32, raw);
//  - a block's pooled key is the softmax mixture of its tokens' keys over
//    the tokens' gates and the compressor's positional encoding, without a
//    norm or a rotation (glm_dsa_pool, glm_dsa_pool_tree);
//  - a row's score of a block is the sum over its 32 heads of the row's
//    projected weight (scaled by 1/sqrt(32 * 128)) times relu(q_h . k_b),
//    whose sign a weight may take, so the score kernels write it sign-mapped
//    to an order-unsigned float and the select restores it with a 32-bit
//    radix (the QSA select's, whose scores are never negative, reads 31).
//  - a lane's pending keys keep their gates with them
//    (GLM_DSA_PENDING_BYTES), so the pending, commit and fold kernels write
//    both through one buffer a lane.

constant constexpr uint kDimension = GLM_DSA_DIMENSION;
constant constexpr uint kHeads = GLM_DSA_HEADS;
constant constexpr uint kBlock = GLM_DSA_BLOCK;
constant constexpr uint kPending = GLM_DSA_PENDING;
constant constexpr uint kPageTokens = SPLASH_TARGET_KV_BLOCK_TOKENS;
constant constexpr uint kPageBlocks = kPageTokens / kBlock;
constant constexpr uint kPendingGatesOffset = GLM_DSA_PENDING_GATES_OFFSET;
// The score's scale of the indexer weights: 1/sqrt(heads * dimension).
constant constexpr float kScoreScale = 0.015625f; // 1/64

// Lane `lane` of a dispatch of `lanes`, none past a batch.
inline bool dsa_lane(uint lane, uint lanes) {
  return lane < min(lanes, SPLASH_MAXIMUM_BATCH_WIDTH);
}

// The pooled key of block `block` of a lane's index, its index table's entry
// of the block's page, for the layer whose index is `offset` bytes into each
// entry's plane.
inline device bfloat *dsa_block_key(device const SplashKvPage *index_table, uint offset, uint block) {
  const SplashKvPage entry = index_table[block / kPageBlocks];
  const uint index = splash_kv_page_index(entry);
  return reinterpret_cast<device bfloat *>(splash_kv_extent(entry, index) + offset) +
         (ulong(index) * kPageBlocks + block % kPageBlocks) * kDimension;
}

// The fp32 compressor gates of pending keys slot `slot`.
inline device const float *dsa_pending_gates(device const uint16_t *pending, uint slot) {
  return reinterpret_cast<device const float *>(reinterpret_cast<device const char *>(pending) +
                                                kPendingGatesOffset) +
         slot * kDimension;
}

inline device float *dsa_pending_gates_out(device uint16_t *pending, uint slot) {
  return reinterpret_cast<device float *>(reinterpret_cast<device char *>(pending) + kPendingGatesOffset) +
         slot * kDimension;
}

// The LayerNorm of the threadgroup's kDimension values, one per thread:
// (value - mean) * rsqrt(variance + eps) * weight + bias, two passes, eps the
// kernels' kRmsEpsilon, which GLM's LayerNorms share (1e-6).
inline float dsa_layer_norm_scale(float value, threadgroup float *scratch, threadgroup float *mean, uint lane,
                                  uint sg, uint tid) {
  const float partial = simd_sum(value);
  if (lane == 0) scratch[sg] = partial;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) total += scratch[g];
  const float center = total / kDimension;
  if (tid == 0) *mean = center;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float centered = value - center;
  const float squares = simd_sum(centered * centered);
  if (lane == 0) scratch[sg] = squares;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float variance = 0.0f;
  for (uint g = 0; g < kDimension / 32; ++g) variance += scratch[g];
  return rsqrt(variance / kDimension + kRmsEpsilon);
}

// The pooled key of one block: per dimension, the softmax of its tokens'
// compressor gates plus the block's positional encoding (`encoding`, fp32
// [block][dimension], token t's at t * kDimension), over the block's tokens,
// times the tokens' keys. `token_key`/`token_gate` place token t's key (bf16)
// and gate (fp32), from the rows or the lane's pending keys.
inline void dsa_pool_store(BlockIndexerBlock block, uint first, device const bfloat *keys,
                           device const float *gates, device const uint16_t *pending, device const float *encoding,
                           device bfloat *out, uint tid) {
  float logits[kBlock], keys_float[kBlock];
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) {
    const uint position = block.position + t;
    if (position >= first) {
      keys_float[t] = float(keys[ulong(position - first) * kDimension + tid]);
      logits[t] = gates[ulong(position - first) * kDimension + tid] + encoding[t * kDimension + tid];
    } else {
      keys_float[t] = float(bfloat(pending[t * kDimension + tid]));
      logits[t] = dsa_pending_gates(pending, t)[tid] + encoding[t * kDimension + tid];
    }
  }
  float top = -INFINITY;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) top = max(top, logits[t]);
  float probabilities[kBlock], sum = 0.0f;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) {
    probabilities[t] = fast::exp(logits[t] - top);
    sum += probabilities[t];
  }
  float pooled = 0.0f;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) pooled += probabilities[t] / sum * keys_float[t];
  out[tid] = bfloat(pooled);
}

// Threadgroup (row, head, sequence) of kDimension threads, of the sequence's
// rows its entry of the command's layout holds: the 32 query heads are
// written as bf16 [rows][heads][dim]; the key head (head == heads) is
// LayerNorm'd with bias and written bf16 to the row's keys, and its
// compressor gate copied fp32 to the row's gates. A row past its sequence's
// rows, or a sequence whose rows run past the command's, writes nothing.
kernel void glm_dsa_project(device const float *query [[buffer(0)]],
                            device const float *key [[buffer(1)]],
                            device const float *gate [[buffer(2)]],
                            device const float *key_norm [[buffer(3)]],
                            device const float *key_bias [[buffer(4)]],
                            device bfloat *queries [[buffer(5)]],
                            device bfloat *keys [[buffer(6)]],
                            device float *gates [[buffer(7)]],
                            device const SplashLaneRows *layout [[buffer(8)]],
                            constant BlockIndexerProjectParams &p [[buffer(9)]],
                            uint3 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float scratch[kDimension / 32];
  threadgroup float mean;
  const uint head = group.y;
  if (!dsa_lane(group.z, p.sequences))
    return;
  const SplashLaneRows rows = layout[group.z];
  if (group.x >= rows.rows || ulong(rows.first) + rows.rows > p.rows)
    return;
  const ulong row = ulong(rows.first) + group.x;
  if (head == kHeads) {
    const float value = key[row * kDimension + tid];
    const float scale = dsa_layer_norm_scale(value, scratch, &mean, lane, sg, tid);
    keys[row * kDimension + tid] = bfloat((value - mean) * scale * key_norm[tid] + key_bias[tid]);
    gates[row * kDimension + tid] = gate[row * kDimension + tid];
    return;
  }
  queries[(row * kHeads + head) * kDimension + tid] = bfloat(query[(row * kHeads + head) * kDimension + tid]);
}

// Threadgroup per block of a prompt sequence of kDimension threads: the
// softmax-gated mixture of the block's tokens' keys into the sequence's
// index. A token from the sequence's first row on is a row's; one before it
// is in the sequence's pending keys and gates, whose open block this is.
kernel void glm_dsa_pool(device const BlockIndexerBlock *blocks [[buffer(0)]],
                         device const bfloat *keys [[buffer(1)]],
                         device const float *gates [[buffer(2)]],
                         device const uint16_t *pending [[buffer(3)]],
                         device const float *encoding [[buffer(4)]],
                         device const SplashKvPage *index_table [[buffer(5)]],
                         constant BlockIndexerSequenceParams &p [[buffer(6)]],
                         uint index [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  if (index >= p.blocks)
    return;
  const BlockIndexerBlock block = blocks[index];
  dsa_pool_store(block, p.first_position, keys, gates, pending, encoding,
                 dsa_block_key(index_table, p.index_offset, block.position / kBlock), tid);
}

// Threadgroup (row, lane) of kDimension threads over a verify step's lanes'
// rows on the device: a row whose position, its lane's anchor plus its
// depth, ends a block pools the block from its path, its own key and gate
// and its parents' back to the anchor and, for the block's tokens before the
// anchor, the lane's pending keys and gates, in the order of the tokens as
// glm_dsa_pool mixes them; into its block key. Every other row pools
// nothing.
kernel void glm_dsa_pool_tree(device const BlockIndexerBlock *blocks [[buffer(0)]],
                              device const bfloat *keys [[buffer(1)]],
                              device const float *gates [[buffer(2)]],
                              device const SplashTreeRow *tree [[buffer(3)]],
                              device const SplashLaneRows *lane_rows [[buffer(4)]],
                              device const uint16_t *pending0 [[buffer(5)]],
                              device const uint16_t *pending1 [[buffer(6)]],
                              device const uint16_t *pending2 [[buffer(7)]],
                              device const uint16_t *pending3 [[buffer(8)]], device const uint16_t *pending4 [[buffer(9)]], device const uint16_t *pending5 [[buffer(10)]], device const uint16_t *pending6 [[buffer(11)]], device const uint16_t *pending7 [[buffer(12)]],
                              device const float *encoding [[buffer(13)]],
                              device bfloat *block_keys [[buffer(14)]],
                              constant BlockIndexerTreeParams &p [[buffer(15)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
  const uint batch = group.y;
  if (!dsa_lane(batch, p.lanes))
    return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows)
    return;
  const uint anchor = p.first_position[batch], last = anchor + tree[rows.first + group.x].depth;
  const uint index = last / kBlock - anchor / kBlock;
  if (last % kBlock != kBlock - 1 || index >= p.counts[batch])
    return;
  const BlockIndexerBlock block = blocks[ulong(batch) * p.lane_records + index];
  // The rows of the block's tokens from the anchor on: the row at its last,
  // each parent one token before its child.
  uint path[kBlock] = {};
  uint at = group.x;
  for (uint t = kBlock; t-- > 0 && block.position + t >= anchor;) {
    path[t] = at;
    if (block.position + t > anchor) at = tree[rows.first + at].parent;
  }
  device const uint16_t *pending = SPLASH_LANE_BINDING(batch, pending0, pending1, pending2, pending3, pending4, pending5, pending6, pending7);
  float logits[kBlock], keys_float[kBlock];
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) {
    const uint position = block.position + t;
    if (position >= anchor) {
      keys_float[t] = float(keys[(ulong(rows.first) + path[t]) * kDimension + tid]);
      logits[t] = gates[(ulong(rows.first) + path[t]) * kDimension + tid] + encoding[t * kDimension + tid];
    } else {
      keys_float[t] = float(bfloat(pending[t * kDimension + tid]));
      logits[t] = dsa_pending_gates(pending, t)[tid] + encoding[t * kDimension + tid];
    }
  }
  float top = -INFINITY;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) top = max(top, logits[t]);
  float probabilities[kBlock], sum = 0.0f;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) {
    probabilities[t] = fast::exp(logits[t] - top);
    sum += probabilities[t];
  }
  float pooled = 0.0f;
#pragma unroll
  for (uint t = 0; t < kBlock; ++t) pooled += probabilities[t] / sum * keys_float[t];
  block_keys[(ulong(rows.first) + group.x) * kDimension + tid] = bfloat(pooled);
}

// One layer's pending keys and gates of a lane after its tokens before `end`
// (a thread per dimension): those of the block they leave open, from
// end / kBlock * kBlock on, and zero from `end` on. Slot s of the block holds
// the step's row rows[s] from position `first` on, or before `first` the
// lane's pending keys and gates before the step.
inline void dsa_store_pending(device const bfloat *keys, device const float *gates,
                              thread const uint (&rows)[kPending], device const uint16_t *pending_in,
                              device uint16_t *pending_out, uint first, uint end, uint tid) {
  const uint open = end / kBlock * kBlock;
  for (uint slot = 0; slot < kPending; ++slot) {
    const uint position = open + slot;
    bfloat key = bfloat(0.0f);
    float gate = 0.0f;
    if (position < end) {
      if (position >= first) {
        key = keys[ulong(rows[slot]) * kDimension + tid];
        gate = gates[ulong(rows[slot]) * kDimension + tid];
      } else {
        key = bfloat(pending_in[slot * kDimension + tid]);
        gate = dsa_pending_gates(pending_in, slot)[tid];
      }
    }
    pending_out[slot * kDimension + tid] = uint16_t(key);
    dsa_pending_gates_out(pending_out, slot)[tid] = gate;
  }
}

// One threadgroup of kDimension threads: a sequence's pending keys and gates
// of one layer after its first `retained` rows from first_position, a count
// the host knows, its rows' keys and gates in their order.
kernel void glm_dsa_pending(device const bfloat *keys [[buffer(0)]],
                            device const float *gates [[buffer(1)]],
                            device const uint16_t *pending_in [[buffer(2)]],
                            device uint16_t *pending_out [[buffer(3)]],
                            constant BlockIndexerPendingParams &p [[buffer(4)]],
                            uint tid [[thread_index_in_threadgroup]]) {
  const uint end = p.first_position + p.retained, open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint slot = 0; slot < kPending; ++slot)
    if (open + slot >= p.first_position) rows[slot] = open + slot - p.first_position;
  dsa_store_pending(keys, gates, rows, pending_in, pending_out, p.first_position, end, tid);
}

// Threadgroup (layer, lane) of kDimension threads, once a verify accepted a
// path of each lane's rows (a row mask, metal/abi/VerifyTree.h, of the lane's
// rows on the device): each block a row of the path completes goes into the
// layer's index, its pooled key that row's block key (glm_dsa_pool_tree),
// and the lane's pending keys and gates of the layer become those of the
// block the path leaves open, its rows' keys and gates there by depth. The
// fp32 gates follow the bf16 keys in their one buffer, p.gates_offset bytes
// in (the inline binding capacity's). A lane's pending keys of every layer
// follow each other. A fold (p.fold_rows) takes the path's first p.fold_rows
// rows alone and writes their pending keys alone, those the commit writes
// where the lane retained exactly those rows: the index is the lane's
// commit's. A path of fewer leaves its pending_out as it was.
kernel void glm_dsa_commit(device const uint16_t *keys_gates [[buffer(0)]],
                           device const bfloat *block_keys [[buffer(1)]],
                           device const uint *paths [[buffer(2)]],
                           device const SplashLaneRows *lane_rows [[buffer(3)]],
                           device const uint16_t *pending_in0 [[buffer(4)]],
                           device const uint16_t *pending_in1 [[buffer(5)]],
                           device const uint16_t *pending_in2 [[buffer(6)]],
                           device const uint16_t *pending_in3 [[buffer(7)]], device const uint16_t *pending_in4 [[buffer(8)]], device const uint16_t *pending_in5 [[buffer(9)]], device const uint16_t *pending_in6 [[buffer(10)]], device const uint16_t *pending_in7 [[buffer(11)]],
                           device uint16_t *pending_out0 [[buffer(12)]],
                           device uint16_t *pending_out1 [[buffer(13)]],
                           device uint16_t *pending_out2 [[buffer(14)]],
                           device uint16_t *pending_out3 [[buffer(15)]], device uint16_t *pending_out4 [[buffer(16)]], device uint16_t *pending_out5 [[buffer(17)]], device uint16_t *pending_out6 [[buffer(18)]], device uint16_t *pending_out7 [[buffer(19)]],
                           device const SplashKvPage *index_table0 [[buffer(20)]],
                           device const SplashKvPage *index_table1 [[buffer(21)]],
                           device const SplashKvPage *index_table2 [[buffer(22)]],
                           device const SplashKvPage *index_table3 [[buffer(23)]], device const SplashKvPage *index_table4 [[buffer(24)]], device const SplashKvPage *index_table5 [[buffer(25)]], device const SplashKvPage *index_table6 [[buffer(26)]], device const SplashKvPage *index_table7 [[buffer(27)]],
                           constant GlmDsaCommitParams &p [[buffer(28)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  const uint layer = group.x, batch = group.y;
  if (!dsa_lane(batch, p.lanes))
    return;
  const uint path = paths[batch], anchor = p.first_position[batch], retained = popcount(path);
  const uint taken = p.fold_rows ? p.fold_rows : retained;
  if (taken > retained)
    return;
  const uint end = anchor + taken;
  const ulong first = ulong(layer) * p.layer_rows + lane_rows[batch].first;
  // The path's rows by depth, the anchor's first.
  if (!p.fold_rows) {
    device const SplashKvPage *index_table =
        SPLASH_LANE_BINDING(batch, index_table0, index_table1, index_table2, index_table3, index_table4, index_table5, index_table6, index_table7);
    uint depth = 0;
    for (uint rest = path; rest; rest &= rest - 1, ++depth)
      if ((anchor + depth) % kBlock == kBlock - 1)
        dsa_block_key(index_table, layer * p.index_layer_bytes, (anchor + depth) / kBlock)[tid] =
            block_keys[(first + ctz(rest)) * kDimension + tid];
  }
  // The rows of the path's tokens in the block it leaves open, by depth.
  const uint open = end / kBlock * kBlock;
  uint rows[kPending] = {};
  for (uint position = max(open, anchor); position < end; ++position)
    rows[position - open] = splash_path_row(path, position - anchor);
  const ulong pending = ulong(layer) * GLM_DSA_PENDING_BYTES;
  device const char *in = reinterpret_cast<device const char *>(
      SPLASH_LANE_BINDING(batch, pending_in0, pending_in1, pending_in2, pending_in3, pending_in4, pending_in5, pending_in6, pending_in7)) + pending;
  device char *out = reinterpret_cast<device char *>(
      SPLASH_LANE_BINDING(batch, pending_out0, pending_out1, pending_out2, pending_out3, pending_out4, pending_out5, pending_out6, pending_out7)) + pending;
  device const bfloat *keys = reinterpret_cast<device const bfloat *>(keys_gates) + first * kDimension;
  device const float *gates =
      reinterpret_cast<device const float *>(reinterpret_cast<device const char *>(keys_gates) + p.gates_offset) +
      first * kDimension;
  dsa_store_pending(keys, gates, rows,
                    reinterpret_cast<device const uint16_t *>(in), reinterpret_cast<device uint16_t *>(out), anchor,
                    end, tid);
}

// The score kernels' tiles: kScoreRows rows of a lane by kScoreBlocks blocks,
// a threadgroup of kScoreThreads threads each. The tile's query heads and its
// blocks' pooled keys are gathered into threadgroup memory, every head's dot
// product of the tile is one MPP product, and a row's score of a block sums
// its heads' weights times relu, sign-mapped to an order-unsigned float.
constant constexpr uint kScoreRows = GLM_DSA_SCORE_ROWS;
constant constexpr uint kScoreBlocks = GLM_DSA_SCORE_BLOCKS;
constant constexpr uint kScoreThreads = GLM_DSA_SCORE_THREADS;
// 16-byte chunks of a head's (or a key's) row.
constant constexpr uint kScoreChunks = kDimension * sizeof(bfloat) / sizeof(uint4);

// The scratch of a score tile.
struct DsaScoreTile {
  alignas(16) bfloat q[kScoreRows * kHeads * kDimension];
  alignas(16) bfloat k[kScoreBlocks * kDimension];
  float products[kScoreRows * kHeads * kScoreBlocks];
};

// The tile's query heads: `rows` rows from `queries` (the first's heads),
// zero past them.
inline void dsa_load_queries(threadgroup DsaScoreTile &tile, device const bfloat *queries, uint rows, uint tid) {
  device const uint4 *source = reinterpret_cast<device const uint4 *>(queries);
  for (uint chunk = tid; chunk < kScoreRows * kHeads * kScoreChunks; chunk += kScoreThreads)
    reinterpret_cast<threadgroup uint4 *>(tile.q)[chunk] =
        chunk / (kHeads * kScoreChunks) < rows ? source[chunk] : uint4(0);
}

// Every head's dot product of the tile's rows and keys, once both are loaded:
// products[(row * kHeads + head) * kScoreBlocks + key].
inline void dsa_tile_products(threadgroup DsaScoreTile &tile) {
  constexpr ushort M = kScoreRows * kHeads, N = kScoreBlocks, D = kDimension;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto qt = tensor(tile.q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto descriptor =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<descriptor, execution_simdgroups<kScoreThreads / 32>> product;
  auto dots = product.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  product.run(q0, k0, dots);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The tile's row `row`'s score of its key `key`: sum over the heads of the
// row's scaled weight times relu of the product, sign-mapped to an
// order-unsigned float for the 32-bit radix select (a score may be negative).
inline float dsa_tile_score(threadgroup const DsaScoreTile &tile, device const float *weights, uint row, uint key) {
  float score = 0.0f;
  for (uint h = 0; h < kHeads; ++h)
    score += weights[row * kHeads + h] * kScoreScale * max(tile.products[(row * kHeads + h) * kScoreBlocks + key], 0.0f);
  const uint bits = as_type<uint>(score);
  return as_type<float>(bits & 0x80000000u ? ~bits : bits | 0x80000000u);
}

// Key `key` of the tile, blocks of the index from block0: zero past `blocks`.
inline void dsa_load_index(threadgroup DsaScoreTile &tile, device const SplashKvPage *index_table, uint offset,
                           uint block0, uint blocks, uint tid) {
  for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
    const uint block = block0 + chunk / kScoreChunks;
    uint4 data = 0;
    if (block < blocks)
      data = reinterpret_cast<device const uint4 *>(dsa_block_key(index_table, offset, block))[chunk % kScoreChunks];
    reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
  }
}

// Threadgroup per tile of kScoreRows rows of a prompt sequence's batch by
// kScoreBlocks blocks: each row's scores of the tile's complete blocks, in
// the score scratch's rows from the batch's first; a tile past the batch's
// rows has none.
kernel void glm_dsa_score(device const bfloat *queries [[buffer(0)]],
                          device const float *weights [[buffer(1)]],
                          device const SplashKvPage *index_table [[buffer(2)]],
                          device float *scores [[buffer(3)]],
                          constant BlockIndexerSequenceParams &p [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup DsaScoreTile tile;
  const uint row0 = group.y * kScoreRows, block0 = group.x * kScoreBlocks;
  if (row0 >= p.rows)
    return;
  const uint last = min(p.rows, row0 + kScoreRows);
  // Rows attend sparsely past top_blocks complete blocks; complete blocks
  // grow with the row.
  const uint complete = (p.first_position + p.row_offset + last) / kBlock;
  if (block0 >= complete || complete <= p.top_blocks)
    return;
  dsa_load_queries(tile, queries + (ulong(p.row_offset) + row0) * kHeads * kDimension, last - row0, tid);
  dsa_load_index(tile, index_table, p.index_offset, block0, complete, tid);
  dsa_tile_products(tile);
  device const float *row_weights = weights + (ulong(p.row_offset) + row0) * kHeads;
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (row0 + r >= p.rows || block0 + b >= complete)
      continue;
    scores[ulong(row0 + r) * p.score_stride + block0 + b] = dsa_tile_score(tile, row_weights, r, b);
  }
}

// Threadgroup per tile of kScoreRows rows of a verify lane's rows on the
// device by kScoreBlocks blocks; a row's scores sit at its row of the step.
// The grid's last tile of a row of tiles takes the lane's rows' block keys
// as its keys (zero for a row that completes no block) and scores, for each
// of its rows, every block the row's path completes from the key of the
// path's row at the block's last token; the tiles before it score the blocks
// complete before the lane's anchor from the index. A tile none of whose
// rows can attend sparsely (its last row's position bounds theirs) scores
// nothing.
static_assert(SPLASH_TARGET_VERIFY_ROWS <= kScoreBlocks, "the last tile holds a key for each of a lane's rows");
kernel void glm_dsa_score_tree(device const bfloat *queries [[buffer(0)]],
                               device const float *weights [[buffer(1)]],
                               device const bfloat *block_keys [[buffer(2)]],
                               device const SplashTreeRow *tree [[buffer(3)]],
                               device const SplashLaneRows *lane_rows [[buffer(4)]],
                               device const SplashKvPage *index_table0 [[buffer(5)]],
                               device const SplashKvPage *index_table1 [[buffer(6)]],
                               device const SplashKvPage *index_table2 [[buffer(7)]],
                               device const SplashKvPage *index_table3 [[buffer(8)]], device const SplashKvPage *index_table4 [[buffer(9)]], device const SplashKvPage *index_table5 [[buffer(10)]], device const SplashKvPage *index_table6 [[buffer(11)]], device const SplashKvPage *index_table7 [[buffer(12)]],
                               device float *scores [[buffer(13)]],
                               constant BlockIndexerTreeParams &p [[buffer(14)]],
                               uint3 group [[threadgroup_position_in_grid]],
                               uint3 groups [[threadgroups_per_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
  threadgroup DsaScoreTile tile;
  const uint row0 = group.y * kScoreRows, batch = group.z;
  if (!dsa_lane(batch, p.lanes))
    return;
  const SplashLaneRows lane = lane_rows[batch];
  if (row0 >= lane.rows)
    return;
  const uint rows = min(kScoreRows, lane.rows - row0), anchor = p.first_position[batch];
  const uint history = anchor / kBlock, block0 = group.x * kScoreBlocks;
  const bool own = group.x + 1 == groups.x;
  if ((anchor + row0 + rows) / kBlock <= p.top_blocks || (!own && block0 >= history))
    return;
  const uint first = lane.first + row0;
  dsa_load_queries(tile, queries + ulong(first) * kHeads * kDimension, rows, tid);
  if (own) {
    for (uint chunk = tid; chunk < kScoreBlocks * kScoreChunks; chunk += kScoreThreads) {
      const uint row = chunk / kScoreChunks;
      uint4 data = 0;
      if (row < lane.rows && (anchor + tree[lane.first + row].depth) % kBlock == kBlock - 1)
        data = reinterpret_cast<device const uint4 *>(block_keys +
                                                      (ulong(lane.first) + row) * kDimension)[chunk % kScoreChunks];
      reinterpret_cast<threadgroup uint4 *>(tile.k)[chunk] = data;
    }
  } else {
    dsa_load_index(tile, SPLASH_LANE_BINDING(batch, index_table0, index_table1, index_table2, index_table3, index_table4, index_table5, index_table6, index_table7),
                   p.index_offset, block0, history, tid);
  }
  dsa_tile_products(tile);
  if (own) {
    // A row's path, its rows by depth from the anchor's.
    if (tid < rows) {
      uint depth = 0;
      for (uint rest = tree[first + tid].ancestors; rest; rest &= rest - 1, ++depth)
        if ((anchor + depth) % kBlock == kBlock - 1)
          scores[ulong(first + tid) * p.score_stride + (anchor + depth) / kBlock] =
              dsa_tile_score(tile, weights + ulong(first) * kHeads, tid, ctz(rest));
    }
    return;
  }
  for (uint index = tid; index < kScoreRows * kScoreBlocks; index += kScoreThreads) {
    const uint r = index / kScoreBlocks, b = index % kScoreBlocks;
    if (r >= rows || block0 + b >= history)
      continue;
    scores[ulong(first + r) * p.score_stride + block0 + b] =
        dsa_tile_score(tile, weights + ulong(first + r) * kHeads, r, b);
  }
}

// A row's bitmap of attended blocks, a threadgroup per row. The QSA select's
// (block_indexer.metal), over 32 bits: the DSA score kernels store a score
// sign-mapped to an order-unsigned float, whose whole bit pattern the radix
// reads (a score may be negative, so the sign bit ranks too). A row with at
// most top_blocks complete blocks attends causally to all of them; past
// that, to the top_blocks highest-scoring complete blocks (ties broken
// towards the earlier block). In both cases it also attends to the block
// after its complete ones (the tail), which holds its tokens past them, if
// any.
constant constexpr uint kSelectBits = 11;
constant constexpr uint kSelectThreads = GLM_DSA_SELECT_THREADS;
constant constexpr uint kCandidates = 4096;

// The scratch of a select.
struct DsaSelectScratch {
  atomic_uint histogram[1u << kSelectBits];
  uint candidates[kCandidates];
  atomic_uint candidate_count;
  uint simd_counts[kSelectThreads / 32];
  uint threshold[3];
};

// A pass's threshold over its histogram of `bins` bins: the bin of the
// `wanted`-th highest value and how many of it are wanted, in threshold[0]
// and [1], and in threshold[2] whether that is all of it.
inline void dsa_threshold(threadgroup DsaSelectScratch &x, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = (1u << kSelectBits) / kSelectThreads;
  static_assert((1u << kSelectBits) % kSelectThreads == 0, "the threads share the bins out evenly");
  // Thread t sums the t-th run of bins below the top.
  uint run[kRun];
  uint local = 0;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = below < bins ? atomic_load_explicit(&x.histogram[bins - 1 - below], memory_order_relaxed) : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31) x.simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += x.simd_counts[g];
  if (above < wanted && above + local >= wanted)
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        x.threshold[0] = bins - 1 - (tid * kRun + j);
        x.threshold[1] = wanted - above;
        x.threshold[2] = run[j] == wanted - above;
        break;
      }
      above += run[j];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Words [0, words) of the bitmap of a row with `complete` complete blocks,
// whose sign-mapped scores `s` holds.
inline void dsa_select_row(device const float *s, uint complete, uint words, device uint *bits, uint top_blocks,
                           threadgroup DsaSelectScratch &x, uint tid, uint lane, uint sg) {
  constexpr uint kBins = 1u << kSelectBits;
  if (complete <= top_blocks) {
    // Blocks 0..complete, the tail included; later bits stay clear.
    for (uint w = tid; w < words; w += kSelectThreads) {
      const uint first = w * 32;
      const uint end = complete + 1;
      bits[w] = first >= end ? 0u : (end - first >= 32 ? ~0u : (1u << (end - first)) - 1u);
    }
    return;
  }
  uint prefix = 0, prefix_mask = 0, wanted = top_blocks;
  bool gathered = false, all = false;
  for (int high = 31; high >= 0 && !all; high -= int(kSelectBits)) {
    const uint width = min(kSelectBits, uint(high) + 1), shift = uint(high) + 1 - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < kBins; i += kSelectThreads) atomic_store_explicit(&x.histogram[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (gathered) {
      const uint count = atomic_load_explicit(&x.candidate_count, memory_order_relaxed);
      for (uint i = tid; i < count; i += kSelectThreads) {
        const uint v = x.candidates[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    } else {
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&x.histogram[(v >> shift) & (bins - 1)], 1u, memory_order_relaxed);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dsa_threshold(x, bins, wanted, tid, lane, sg);
    prefix |= x.threshold[0] << shift;
    prefix_mask |= (bins - 1) << shift;
    wanted = x.threshold[1];
    all = x.threshold[2];
    // The first pass's bin, if it holds fewer than kCandidates scores, for
    // the passes after it.
    if (high == 31 && !all &&
        atomic_load_explicit(&x.histogram[x.threshold[0]], memory_order_relaxed) <= kCandidates) {
      if (tid == 0) atomic_store_explicit(&x.candidate_count, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint b = tid; b < complete; b += kSelectThreads) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          x.candidates[atomic_fetch_add_explicit(&x.candidate_count, 1u, memory_order_relaxed)] = v;
      }
      gathered = true;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Each simdgroup writes a run of whole words, a ballot of 32 consecutive
  // scores each. Unless every score equal to the threshold is taken, a pass
  // first counts each run's, so that the earliest are.
  constexpr uint kSimdgroups = kSelectThreads / 32;
  const uint per = (words + kSimdgroups - 1) / kSimdgroups;
  const uint w0 = min(sg * per, words), w1 = min(w0 + per, words);
  uint before = 0;
  if (!all) {
    uint equal = 0;
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32 + lane;
      equal += b < complete && (as_type<uint>(s[b]) & prefix_mask) == prefix ? 1u : 0u;
    }
    equal = simd_sum(equal);
    if (lane == 0) x.simd_counts[sg] = equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = 0; g < sg; ++g) before += x.simd_counts[g];
  }
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32 + lane;
    const uint v = b < complete ? as_type<uint>(s[b]) & prefix_mask : 0u;
    const bool equal = b < complete && v == prefix;
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(equal)));
    const bool take =
        (b < complete && v > prefix) || (equal && (all || before + popcount(equals & ((1u << lane) - 1u)) < wanted));
    uint word = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (w == complete / 32) word |= 1u << (complete % 32);
    if (lane == 0) bits[w] = word;
    before += popcount(equals);
  }
}

// A threadgroup per row of a prompt sequence's batch.
kernel void glm_dsa_select(device const float *scores [[buffer(0)]],
                           device uint *mask [[buffer(1)]],
                           constant BlockIndexerSequenceParams &p [[buffer(2)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DsaSelectScratch scratch;
  if (row >= p.rows)
    return;
  const uint complete = (p.first_position + p.row_offset + row + 1) / kBlock;
  dsa_select_row(scores + ulong(row) * p.score_stride, complete,
                 min(p.mask_words, (complete + BLOCK_INDEXER_TILE_SLACK) / 32 + 1),
                 mask + (ulong(p.row_offset) + row) * p.mask_words, p.top_blocks, scratch, tid, lane, sg);
}

// The same for a verify lane's rows on the device, a row at its anchor's
// position plus its depth. Its K/V sit at the slots of the lane's rows from
// the anchor's (metal/abi/VerifyTree.h), so its bitmap names the blocks of
// slots it reads: below the anchor's block the blocks it attends, and from
// that block on the blocks of the slots of its path's rows in blocks it
// attends, which it writes as its row mask (a bit per row of its lane), and,
// as a chain's do, the words the tiles that hold it list from, by its slot.
// The anchor's block holds the slots of the lane's first rows, at positions
// in it whatever their depths, so its bit is the block's, as below it.
kernel void glm_dsa_select_tree(device const float *scores [[buffer(0)]],
                                device const SplashTreeRow *tree [[buffer(1)]],
                                device const SplashLaneRows *lane_rows [[buffer(2)]],
                                device uint *mask [[buffer(3)]],
                                device uint *row_masks [[buffer(4)]],
                                constant BlockIndexerTreeParams &p [[buffer(5)]],
                                uint2 group [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup DsaSelectScratch scratch;
  const uint batch = group.y;
  if (!dsa_lane(batch, p.lanes))
    return;
  const SplashLaneRows rows = lane_rows[batch];
  if (group.x >= rows.rows)
    return;
  const uint row = rows.first + group.x, anchor = p.first_position[batch], slot = anchor + group.x;
  const SplashTreeRow place = tree[row];
  const uint words = min(p.mask_words, ((slot + 1) / kBlock + BLOCK_INDEXER_TILE_SLACK) / 32 + 1);
  device uint *bits = mask + ulong(row) * p.mask_words;
  dsa_select_row(scores + ulong(row) * p.score_stride, (anchor + place.depth + 1) / kBlock, words, bits,
                 p.top_blocks, scratch, tid, lane, sg);
  threadgroup_barrier(mem_flags::mem_device);
  if (tid)
    return;
  uint attended = 0, depth = 0;
  for (uint rest = place.ancestors; rest; rest &= rest - 1, ++depth) {
    const uint block = (anchor + depth) / kBlock;
    if ((bits[block / 32] >> (block % 32)) & 1u) attended |= 1u << ctz(rest);
  }
  row_masks[row] = attended;
  const uint first = anchor / kBlock;
  for (uint w = first / 32; w < min(words, (slot + 1) / kBlock / 32 + 1); ++w)
    bits[w] &= w == first / 32 ? (1u << (first % 32)) - 1u : 0u;
  for (uint rest = attended; rest; rest &= rest - 1) {
    const uint block = (anchor + ctz(rest)) / kBlock;
    bits[block / 32] |= 1u << (block % 32);
  }
}
