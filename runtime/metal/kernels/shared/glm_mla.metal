#include "metal/abi/KernelABI.h"
#include "metal/kernels/common/attention_gate.h"
#include "metal/kernels/common/attention_sequence.h"
#include "metal/kernels/common/attention_store.h"
#include "metal/kernels/common/kv_extent.h"
#include "metal/kernels/common/lane_bindings.h"
#include "metal/kernels/common/sparse_attention_tile.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// GLM-5.3-Flash's MLA attention (its 11 DSA layers, model/Glm5Next.hpp): one
// KV head of the kvLoraRank-wide latent the pages hold (token-major keys and
// values, the same latent twice, so the shared sparse gather, path commit and
// staging read it as any layout's), the q LoRA absorbed per head into
// queries of the latent's width, 64 query heads of 512 dimensions, and no
// output gate. The sparse split runs a tile's rows one at a time, M = 64
// fused rows each, so the step's staged keys/values (16 KiB) and its scores
// fit the 32 KiB threadgroup limit where one 512-fused-row tile would not;
// its rows' partials and statistics take the slots of the shared layout
// (ops::PagedAttention), which the reduce combines as it does any sparse
// layer's, writing the rows as the per-head V expansion's input.

constant constexpr uint kHeads = 1;    // KV heads
constant constexpr uint kGroup = 64;   // query heads of the KV head
constant constexpr uint kRows = SPLASH_ATTENTION_TILE_ROWS;
constant constexpr uint kDim = 512;    // the latent's width
constant constexpr uint kHeadsOut = 64; // the attention's heads
constant constexpr float kScoreScale = 0.0625f; // 1/sqrt(256), kq_scale

// Threadgroup (1, row, sequence) of kDim threads: the row's kvLoraRank-wide
// latent, normalized in fp32, stored to the row's page slot as both the keys
// and the values (the latent is both), bf16. A row past its sequence's rows
// writes nothing.
kernel void glm_mla_kv_store(device const float *latent [[buffer(0)]],
                             device const SplashKvPage *page_table0 [[buffer(1)]],
                             device const SplashKvPage *page_table1 [[buffer(2)]],
                             device const SplashKvPage *page_table2 [[buffer(3)]],
                             device const SplashKvPage *page_table3 [[buffer(4)]], device const SplashKvPage *page_table4 [[buffer(5)]], device const SplashKvPage *page_table5 [[buffer(6)]], device const SplashKvPage *page_table6 [[buffer(7)]], device const SplashKvPage *page_table7 [[buffer(8)]],
                             device const SplashLaneRows *layout [[buffer(9)]],
                             constant SplashAttentionParams &params [[buffer(10)]],
                             uint3 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  if (group.x != 0 || !splash_attention_rows_valid(params, sequence) || group.y >= sequence.row_bound)
    return;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (group.y >= rows.rows)
    return;
  const bfloat value = bfloat(latent[(ulong(rows.first) + group.y) * kDim + tid]);
  const SplashKvPage page = splash_store_page(
      SPLASH_LANE_BINDING(group.z, page_table0, page_table1, page_table2, page_table3, page_table4, page_table5, page_table6, page_table7),
      sequence, group.y);
  const SplashKvPageTensors<bfloat> slab =
      SplashKvAddressing<kHeads, kDim, bfloat>(params.kv, 0).page(page);
  const uint token = (sequence.committed_tokens + group.y) % SplashKvPageTokens;
  slab.keys[splash_kv_key_index<kHeads, kDim>(0, 0, token, tid)] = value;
  slab.values[splash_kv_value_index<kHeads, kDim, true>(0, 0, token, tid)] = value;
}

// One Q8_0 block's scale (metal/kernels/common/quant_formats.h FmtQ80: 32
// int8 codes and a half scale, 34 bytes).
struct GlmQ80Block {
  ushort scale_bits;
  char codes[32];
};

// Threadgroup (head, row, sequence) of kDim threads: the row's query head
// absorbed into the latent's width, out[c] = sum over the qk-nope dimensions
// n of q[row][head][n] times the head's K expansion row (attn_k_b's Q8_0
// rows, row head * kDim + c of 256 inputs), staged for the attention as its
// queries ([row][head][dimension] of the one KV head). A row past its
// sequence's rows writes nothing.
kernel void glm_mla_absorb(device const bfloat *q [[buffer(0)]],
                           device const char *weights [[buffer(1)]],
                           device bfloat *queries [[buffer(2)]],
                           device const SplashLaneRows *layout [[buffer(3)]],
                           constant SplashAttentionParams &params [[buffer(4)]],
                           uint3 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kNope = 256, kBlocks = kNope / 32;
  threadgroup float head_q[kNope];
  constant SplashAttentionSequence &sequence = params.sequence[group.z];
  if (group.x >= kHeadsOut || group.y >= sequence.row_bound)
    return;
  const SplashAttentionRows rows = splash_attention_rows(layout, params, group.z);
  if (group.y >= rows.rows)
    return;
  const ulong row = ulong(rows.first) + group.y;
  if (tid < kNope) head_q[tid] = float(q[(row * kHeadsOut + group.x) * kNope + tid]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const GlmQ80Block *blocks =
      reinterpret_cast<device const GlmQ80Block *>(weights + (ulong(group.x) * kDim + tid) * (kBlocks * sizeof(GlmQ80Block)));
  float sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < kBlocks; ++j) {
    const GlmQ80Block block = blocks[j];
    float dot = 0.0f;
#pragma unroll
    for (uint e = 0; e < 32; ++e) dot += float(block.codes[e]) * head_q[j * 32 + e];
    sum += float(as_type<half>(block.scale_bits)) * dot;
  }
  // The staging rows the sparse split reads: the sequence's stage row and
  // chunk stride place the KV head's rows (ops::PagedAttention).
  queries[((ulong(sequence.stage_row) + group.y) * kGroup + group.x) * kDim + tid] = bfloat(sum);
}

// Threadgroup (head, row) of 256 threads: the row's attention output of head
// `head` (bf16 [rows][head][kDim], the sparse reduce's hidden rows) expanded
// by the head's V projection to 256 values (attn_v_b's Q8_0 rows, row
// head * 256 + c of kDim inputs), the out-projection's input row
// [row][head][256].
kernel void glm_mla_expand(device const bfloat *hidden [[buffer(0)]],
                           device const char *weights [[buffer(1)]],
                           device bfloat *out [[buffer(2)]],
                           constant uint &rows [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kOut = 256, kBlocks = kDim / 32;
  threadgroup float head_v[kDim];
  if (group.x >= kHeadsOut || group.y >= rows)
    return;
  for (uint d = tid; d < kDim; d += kOut)
    head_v[d] = float(hidden[(ulong(group.y) * kHeadsOut + group.x) * kDim + d]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const GlmQ80Block *blocks =
      reinterpret_cast<device const GlmQ80Block *>(weights + (ulong(group.x) * kOut + tid) * (kBlocks * sizeof(GlmQ80Block)));
  float sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < kBlocks; ++j) {
    const GlmQ80Block block = blocks[j];
    float dot = 0.0f;
#pragma unroll
    for (uint e = 0; e < 32; ++e) dot += float(block.codes[e]) * head_v[j * 32 + e];
    sum += float(as_type<half>(block.scale_bits)) * dot;
  }
  out[(ulong(group.y) * kHeadsOut + group.x) * kOut + tid] = bfloat(sum);
}

// The entries of list `index` of the bound lists, at most its stride, or
// without a stride (no lists bound) the blocks of the tile's history — as the
// shared sparse attention's (kernels/shared/sparse_attention.metal).
inline uint splash_sparse_list_count(device const uint *counts, uint stride, uint index,
                                     uint first_position, uint active_rows) {
  return stride ? min(counts[index], stride) : splash_sparse_history_blocks(first_position, active_rows);
}

struct SplashSparseList {
  device const uint *entries;
  device const uint *locations;
  uint count;
};

inline SplashSparseList splash_sparse_list(device const uint *lists, device const uint *counts,
                                           uint stride, uint index, uint first_position,
                                           uint active_rows, device const uint *locations = nullptr) {
  const ulong offset = ulong(index) * stride;
  return {stride ? lists + offset : nullptr, locations ? locations + offset : nullptr,
          splash_sparse_list_count(counts, stride, index, first_position, active_rows)};
}

// One softmax lane of a step: eight consecutive tokens (two blocks) of one
// fused row, whose scores become bf16 probabilities as in
// splash_sparse_softmax_lane, scaled by kScoreScale (1/sqrt(256), the MLA's
// kq_scale) instead of the head dimension's. A token counts when the row's
// bit of its block's entry is set and it is not past the row's causal end,
// nor, for a tree's row, a row of its block off its path or, through a list,
// one its row mask leaves out.
inline void glm_mla_softmax_lane(threadgroup const float *scores, threadgroup bfloat *probabilities,
                                 threadgroup float *row_max, threadgroup float *row_sum,
                                 threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
                                 threadgroup const uint *entries, uint first_position, uint query_row,
                                 uint active_rows, SplashAttentionTree tree, device const uint *attended,
                                 uint lane_index) {
  constexpr uint Tokens = SplashSparseStep<bfloat>::Tokens;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = Tokens / TokensPerLane;
  static_assert(LanesPerRow == 2, "a row's lanes shuffle as a pair");
  const uint fused_row = lane_index / LanesPerRow;
  const uint column = lane_index % LanesPerRow * TokensPerLane;
  const uint row = min(query_row, active_rows - 1);
  const uint causal_end = first_position + row + 1;
  // Of a tree's block, the row's path, through a list only its rows in
  // blocks the row attends: every other token sees all of it.
  const uint anchor = tree.rows ? tree.anchor : causal_end;
  const uint ancestors = tree.rows ? tree.rows[row].ancestors & (attended ? attended[row] : ~0u) : 0u;
  uint allowed = 0;
#pragma unroll
  for (uint slot = 0; slot < 2; ++slot) {
    const uint entry = entries[column / SplashSparseBlockTokens + slot];
    if (entry == SplashSparseNoEntry || !((entry >> row) & 1u))
      continue;
    const uint first = (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) * SplashSparseBlockTokens;
#pragma unroll
    for (uint t = 0; t < SplashSparseBlockTokens; ++t)
      if (first + t < causal_end &&
          (first + t < anchor || ((ancestors >> min(first + t - anchor, 31u)) & 1u)))
        allowed |= 1u << (slot * SplashSparseBlockTokens + t);
  }
  float score[TokensPerLane];
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    float value = scores[fused_row * Tokens + column + j];
    score[j] = (allowed >> j) & 1u ? value * kScoreScale : -INFINITY;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j)
    local_max = max(local_max, score[j]);
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    probability[j] = (allowed >> j) & 1u ? fast::exp(score[j] - next_max) : 0.0f;
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  if (column == 0) {
    const float scale = next_max == -INFINITY || next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    float weighted = (allowed >> j) & 1u ? probability[j] : 0.0f;
    probabilities[fused_row * Tokens + column + j] = bfloat(weighted);
  }
}

// One row of the tile over its split's run of the block list, M = kGroup
// fused rows of one query row, writing the split's partials and statistics
// at the fused rows of the shared layout (row * kGroup + head). The step's
// staged keys and values are the same latent (the store writes both), so the
// shared gather stages both. A Located row reads an entry's block where the
// list's locations name. Five barriers a step, as the shared tile's.
template <bool Located>
inline void glm_mla_sparse_row(device bfloat *row_queries, SplashKvLayer kv, uint kv_head,
                               device const SplashKvPage *page_table, uint first_position, uint query_row,
                               uint active_rows, device const uint *list, uint count,
                               device const uint *locations, device const SplashKvPage *location_pages,
                               threadgroup uint *places, uint splits, uint split, device float *partials,
                               device float *statistics, ulong slot,
                               threadgroup SplashSparseScratch<bfloat, kGroup, kDim> &scratch,
                               SplashAttentionTree tree, device const uint *attended, uint thread_index) {
  constexpr ushort M = kGroup;
  constexpr ushort N = SplashSparseStep<bfloat>::Tokens;
  constexpr uint Blocks = SplashSparseStep<bfloat>::Blocks;
  const uint per_split = splash_sparse_split_entries(count, splits);
  const uint begin = split * per_split;
  if (begin >= count)
    return;
  const uint end = min(count, begin + per_split);
  const uint history = splash_sparse_history_blocks(first_position, active_rows);
  if (thread_index < M) {
    scratch.row_max[thread_index] = -INFINITY;
    scratch.row_sum[thread_index] = 0.0f;
  }

  auto qt = tensor(row_queries, dextents<int, 2>{kDim, M}, array<int, 2>{1, kDim});
  auto st = tensor(scratch.scores, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(scratch.probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> kv_stage(
      scratch.stage, dextents<int, 2>{kDim, N}, array<int, 2>{1, kDim});
  auto q0 = qt.template slice<kDim, M>(0, 0);
  auto p0 = pt.template slice<N, M>(0, 0);
  auto stage0 = kv_stage.template slice<kDim, N>(0, 0);
  const SplashKvAddressing<kHeads, kDim, bfloat> addressing(kv, kv_head);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, kDim, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, kDim, N, false, false, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(stage0), float>();
  const bool running_full =
      uint(running.get_capacity()) * (8u * 32u) == uint(M) * kDim;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  for (uint step = begin; step < end; step += Blocks) {
    if (thread_index < Blocks) {
      constexpr uint PageBlocks = SplashKvPageTokens / SplashSparseBlockTokens;
      const uint index = step + thread_index;
      uint entry = SplashSparseNoEntry;
      if (index < end)
        entry = list ? list[index] : index << SPLASH_ATTENTION_BLOCK_ROW_BITS | ((1u << kRows) - 1u);
      if ((entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) >= history)
        entry = SplashSparseNoEntry;
      scratch.entries[thread_index] = entry;
      if constexpr (Located) {
        const uint location = entry == SplashSparseNoEntry ? SPLASH_ATTENTION_PAGED : locations[index];
        const bool paged = location == SPLASH_ATTENTION_PAGED;
        scratch.pages[thread_index] =
            entry == SplashSparseNoEntry ? SplashKvPage(0)
            : paged                      ? page_table[(entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) / PageBlocks]
                                         : location_pages[location >> SPLASH_ATTENTION_LOCATION_BLOCK_BITS];
        places[thread_index] = (paged ? (entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) : location) % PageBlocks;
      } else {
        scratch.pages[thread_index] =
            entry == SplashSparseNoEntry ? SplashKvPage(0)
                                         : page_table[(entry >> SPLASH_ATTENTION_BLOCK_ROW_BITS) / PageBlocks];
      }
    }
    if (thread_index == 0)
      atomic_store_explicit(&scratch.rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    splash_sparse_gather<kHeads, kDim, bfloat, N, Located>(scratch.stage, scratch.entries, scratch.pages, places,
                                                           addressing, false, thread_index);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto step_scores = qk.template get_destination_cooperative_tensor<
        decltype(q0), decltype(stage0), float>();
    qk.run(q0, stage0, step_scores);
    step_scores.store(st.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // The values replace the keys in the stage while the softmax reads only
    // the scores: the same latent, gathered again.
    splash_sparse_gather<kHeads, kDim, bfloat, N, Located>(scratch.stage, scratch.entries, scratch.pages, places,
                                                           addressing, true, thread_index);
    for (uint lane = thread_index; lane < M * N / 8; lane += 256)
      glm_mla_softmax_lane(scratch.scores, scratch.probabilities, scratch.row_max, scratch.row_sum,
                           scratch.previous_scale, &scratch.rescale, scratch.entries, first_position, query_row,
                           active_rows, tree, attended, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&scratch.rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= scratch.previous_scale[coordinates[1]];
      }
    }
    pv.run(p0, stage0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // The split's partials and statistics at the shared layout's fused rows:
  // slot [row][head][dimension], statistics [row][head]{max, sum}.
  constexpr uint Fused = kRows * kGroup;
  auto target = tensor(partials + slot * Fused * kDim + query_row * kGroup * kDim,
                       dextents<int, 2>{kDim, M}, array<int, 2>{1, kDim});
  running.store(target.template slice<kDim, M>(0, 0));
  if (thread_index < M) {
    statistics[((slot * Fused + query_row * kGroup + thread_index) * 2)] = scratch.row_max[thread_index];
    statistics[((slot * Fused + query_row * kGroup + thread_index) * 2) + 1] = scratch.row_sum[thread_index];
  }
}

// The MLA sparse split's body: group.x is the split (the one KV head), y the
// dispatch's tile, whose sequence's tile t attends through list
// block_list + t. Runs the tile's rows one at a time over the shared
// scratch, as the shared split runs one 8-row tile: its rows' partials take
// the same slots, so the reduce below combines them unchanged.
#define GLM_MLA_SPARSE_SPLIT_BODY(Located, Locations, LocationPages, Places)   \
    threadgroup SplashSparseScratch<bfloat, kGroup, kDim> scratch;               \
    const uint s = splash_attention_sequence_of_tile(params, group.y);           \
    constant SplashAttentionSequence &sequence = params.sequence[s];             \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s);   \
    const uint split = group.x;                                                  \
    const uint tile_index = group.y - sequence.first_tile;                       \
    const SplashAttentionTile tile =                                             \
        splash_attention_tile<kHeads, kGroup, kDim>(params, sequence, rows,      \
                                                    0, tile_index);              \
    if (!tile.active || split >= tile.splits)                                    \
      return;                                                                    \
    const SplashSparseList list = splash_sparse_list(                            \
        lists, counts, sequence.block_stride, sequence.block_list + tile_index,  \
        tile.first_position, tile.active_rows, Locations);                       \
    device const uint *row_attended =                                            \
        params.trees && list.entries                                             \
            ? row_masks + rows.first +                                           \
                  (tile.first_position - sequence.committed_tokens)              \
            : nullptr;                                                           \
    const SplashAttentionTree tree = splash_attention_tree(                      \
        params, sequence, rows, tree_rows, tile.first_position);                 \
    for (uint row = 0; row < tile.active_rows; ++row)                            \
      glm_mla_sparse_row<Located>(queries + tile.offset +                        \
                                      ulong(row) * kGroup * kDim,                \
                         params.kv, 0,                                           \
                         SPLASH_LANE_BINDING(s, page_table0, page_table1,        \
                             page_table2, page_table3, page_table4, page_table5, \
                             page_table6, page_table7),                          \
                         tile.first_position, row, tile.active_rows,             \
                         list.entries, list.count, list.locations,               \
                         LocationPages, Places,                                  \
                         tile.splits, split, partials, statistics,               \
                         tile.first_slot + split, scratch, tree,                 \
                         row_attended ? row_attended : nullptr,                  \
                         thread_index);

kernel void attention_bf16_sparse_kv1_g64_d512_vt(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const SplashKvPage *page_table0 [[buffer(3)]],
    device const SplashKvPage *page_table1 [[buffer(4)]],
    device const SplashKvPage *page_table2 [[buffer(5)]],
    device const SplashKvPage *page_table3 [[buffer(6)]], device const SplashKvPage *page_table4 [[buffer(7)]], device const SplashKvPage *page_table5 [[buffer(8)]], device const SplashKvPage *page_table6 [[buffer(9)]], device const SplashKvPage *page_table7 [[buffer(10)]],
    device const SplashTreeRow *tree_rows [[buffer(11)]],
    device const SplashLaneRows *layout [[buffer(12)]],
    device const uint *lists [[buffer(13)]],
    device const uint *counts [[buffer(14)]],
    device const uint *row_masks [[buffer(15)]],
    constant SplashAttentionParams &params [[buffer(16)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup uint *places = nullptr;
  GLM_MLA_SPARSE_SPLIT_BODY(false, nullptr, nullptr, places)
}

kernel void attention_bf16_sparse_located_kv1_g64_d512_vt(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const SplashKvPage *page_table0 [[buffer(3)]],
    device const SplashKvPage *page_table1 [[buffer(4)]],
    device const SplashKvPage *page_table2 [[buffer(5)]],
    device const SplashKvPage *page_table3 [[buffer(6)]], device const SplashKvPage *page_table4 [[buffer(7)]], device const SplashKvPage *page_table5 [[buffer(8)]], device const SplashKvPage *page_table6 [[buffer(9)]], device const SplashKvPage *page_table7 [[buffer(10)]],
    device const SplashTreeRow *tree_rows [[buffer(11)]],
    device const SplashLaneRows *layout [[buffer(12)]],
    device const uint *lists [[buffer(13)]],
    device const uint *counts [[buffer(14)]],
    device const uint *row_masks [[buffer(15)]],
    device const uint *locations [[buffer(16)]],
    device const SplashKvPage *location_pages [[buffer(17)]],
    constant SplashAttentionParams &params [[buffer(18)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup uint places[SplashSparseStep<bfloat>::Blocks];
  GLM_MLA_SPARSE_SPLIT_BODY(true, locations, location_pages, places)
}

// Combines the splits that took entries of the tile's list and writes the row
// as the V expansion's input rows (the out-projection of the heads the
// expansion widens): the shared layout's fused rows (row * kGroup + head),
// without an output gate. Bindings as the shared sparse reduce's.
#define GLM_MLA_SPARSE_REDUCE(Name, Table)                                       \
  kernel void Name(                                                              \
      device const float *partials [[buffer(0)]],                                \
      device const float *statistics [[buffer(1)]],                              \
      device const bfloat *packed_qkv [[buffer(2)]],                             \
      device bfloat *hidden [[buffer(3)]],                                       \
      device bfloat *table [[buffer(4)]],                                        \
      device float *sums [[buffer(5)]],                                          \
      device const SplashLaneRows *layout [[buffer(6)]],                         \
      device const uint *counts [[buffer(7)]],                                   \
      constant SplashAttentionParams &params [[buffer(8)]],                      \
      uint3 group [[threadgroup_position_in_grid]],                              \
      uint thread_index [[thread_index_in_threadgroup]]) {                       \
    threadgroup float weights[SplashAttentionMaximumSplits];                     \
    threadgroup float group_values[kDim / 32];                                   \
    threadgroup bfloat pairs[kDim];                                              \
    const uint s = splash_attention_sequence_of_tile(params, group.z);           \
    constant SplashAttentionSequence &sequence = params.sequence[s];             \
    const uint fused_row = group.y, tile_index = group.z - sequence.first_tile;  \
    const SplashAttentionRows rows = splash_attention_rows(layout, params, s);   \
    const SplashAttentionTile tile = splash_attention_tile<kHeads, kGroup,       \
        kDim>(params, sequence, rows, group.x, tile_index);                      \
    if (!tile.active || fused_row >= kRows * kGroup || thread_index >= kDim)     \
      return;                                                                    \
    const uint count = splash_sparse_list_count(                                 \
        counts, sequence.block_stride, sequence.block_list + tile_index,         \
        tile.first_position, tile.active_rows);                                  \
    const bfloat value = splash_attention_combine_splits<kGroup, kRows, kDim>(   \
        partials, statistics, tile.active_rows,                                  \
        splash_sparse_written_splits(count, tile.splits), tile.first_slot,       \
        fused_row, thread_index, weights, group_values);                         \
    const SplashAttentionOutput place = splash_attention_output(                 \
        params, s, rows,                                                         \
        tile.first_position - sequence.committed_tokens + fused_row / kGroup);   \
    splash_attention_output_row<kHeadsOut, kHeads, kDim, false, Table>(          \
        value, packed_qkv, hidden, table, sums, place.packed, place.output,      \
        group.x * kGroup + fused_row % kGroup, thread_index, place.writes,       \
        pairs);                                                                  \
  }
GLM_MLA_SPARSE_REDUCE(attention_sparse_reduce_kv1_g64_d512_vt, false)
GLM_MLA_SPARSE_REDUCE(attention_sparse_reduce_kv1_g64_d512_vt_table16, true)
#undef GLM_MLA_SPARSE_REDUCE
