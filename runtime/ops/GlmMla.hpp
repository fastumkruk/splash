#pragma once

// GLM-5.3-Flash's MLA attention glue (kernels/shared/glm_mla.metal), the
// DSA layers' attention beside the sparse split/reduce ops::PagedAttention
// compiles for their layout: the latent KV store (one KV head of
// kvLoraRank values, the pages' keys and values the same latent), the q
// LoRA's absorb of a row's query heads into the latent's width through the
// K expansion's Q8_0 rows, staged as the attention's queries, and the
// per-head V expansion of the reduce's hidden rows to the out-projection's
// input width.

#include "metal/CommandGraph.hpp"
#include "ops/LaneRows.hpp"
#include "ops/PagedAttention.hpp"

#include <cstdint>
#include <span>

namespace splash::ops {

struct GlmMla final {
  // The rows' kvLoraRank-wide latents (bf16, of the kv_a norm) stored to
  // their page slots as both the keys and the values of the layer's pages:
  // one dispatch of a threadgroup a row of every sequence, which a row past
  // its sequence's rows skips. `layout` is the KV layout of the pages (one
  // head, kvLoraRank values, token-major).
  static void addKvStore(metal::CommandGraph &graph, metal::MetalBuffer latent, SplashKvLayer layer,
                         std::span<const metal::MetalBuffer> pageTables,
                         std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                         kv::Layout layout);
  // The rows' query heads of the q LoRA (bf16 [rows][heads][qk-nope]) absorbed
  // into the latent's width through the K expansion's Q8_0 rows
  // (keysExpand.plane0's native rows), staged as the sparse attention's
  // queries ([KV head][row][query head][latent]): one dispatch of a
  // threadgroup a head of a row of every sequence.
  static void addAbsorb(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer weights,
                        metal::MetalBuffer queries, std::span<const kv::ChunkedPrefillParams> sequences,
                        const AttentionRows &rows, kv::Layout layout);
  // The reduce's hidden rows (bf16 [rows][heads][latent]) expanded per head
  // by the V projection's Q8_0 rows (valuesExpand.plane0's native rows) to
  // the out-projection's input rows (bf16 [rows][heads][v-head]): one
  // dispatch of a threadgroup a head of a row of the command's `rows`.
  static void addExpand(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer weights,
                        metal::MetalBuffer out, uint32_t rows);
};

} // namespace splash::ops
