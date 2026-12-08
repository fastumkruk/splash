#include "ops/GlmMla.hpp"

#include "ops/AttentionPlanning.hpp"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"

#include <stdexcept>

namespace splash::ops {

static_assert(SPLASH_MAXIMUM_BATCH_WIDTH == 8, "the lane bindings name eight lanes");

namespace {

// The kernels' constants (kernels/shared/glm_mla.metal): one KV head of the
// kvLoraRank-wide latent, 64 query heads of qk-nope inputs whose V expansion
// is v-head wide.
constexpr uint32_t kLatent = 512;
constexpr uint32_t kHeads = 64;
constexpr uint32_t kNope = 256;
// One Q8_0 block's bytes (32 codes and a half scale), the K and V
// expansions' native rows: the K expansion's 64*512 rows of kNope/32 blocks,
// the V expansion's 64*kNope rows of kLatent/32 blocks, one byte count both.
constexpr uint64_t kQ80BlockBytes = 34;
constexpr uint64_t kWeightsBytes = kHeads * kLatent * (kNope / 32) * kQ80BlockBytes;
static_assert(kWeightsBytes == kHeads * kNope * (kLatent / 32) * kQ80BlockBytes, "K and V expansions match");

// The per-row kernels' params: every sequence's bound rows, staged from its
// stage row on (AttentionPlanning.hpp's commandRows).
kv::AttentionParams rowParams(std::span<const kv::ChunkedPrefillParams> sequences, const CommandRows &command,
                              const AttentionRows &rows, SplashKvLayer layer) {
  kv::AttentionParams params{.sequences = static_cast<uint32_t>(sequences.size()),
                             .first_sequence = 0,
                             .rows = rows.rows,
                             .tiles = 0,
                             .trees = rows.tree ? 1U : 0U,
                             .last_rows = 0,
                             .kv = layer,
                             .sequence = {}};
  for (size_t s = 0; s < sequences.size(); ++s)
    params.sequence[s] = sequenceRows(sequences[s], command, s, 0);
  return params;
}

// The checks the store's and the absorb's dispatches share: the sequences'
// bounds and the command's layout; the store also takes a page table a
// sequence.
CommandRows requireCommand(std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                           kv::Layout layout) {
  const CommandRows command = commandRows(sequences, layout);
  ops::requireRows(rows, command, sequences.size());
  return command;
}

} // namespace

void GlmMla::addKvStore(metal::CommandGraph &graph, metal::MetalBuffer latent, SplashKvLayer layer,
                        std::span<const metal::MetalBuffer> pageTables,
                        std::span<const kv::ChunkedPrefillParams> sequences, const AttentionRows &rows,
                        kv::Layout layout) {
  if (layout.kvHeads != 1 || layout.headDimension != kLatent)
    throw std::invalid_argument("the MLA KV store takes the one-head latent layout");
  if (pageTables.size() != sequences.size())
    throw std::invalid_argument("the MLA KV store takes a page table per sequence");
  for (size_t s = 0; s < sequences.size(); ++s) requirePageTable(pageTables[s], sequences[s]);
  const CommandRows command = requireCommand(sequences, rows, layout);
  requireBytes(latent, uint64_t{rows.rows} * kLatent * sizeof(uint16_t), "MLA latent");
  const auto tables = laneBindings(pageTables);
  metal::BufferList bindings;
  bindings.push_back(std::move(latent));
  bindings.insert(bindings.end(), tables.begin(), tables.end());
  bindings.push_back(rows.layout);
  graph.add("glm_mla_kv_store", std::move(bindings), rowParams(sequences, command, rows, layer),
            {1, command.mostRows, sequences.size()}, {kLatent, 1, 1});
}

void GlmMla::addAbsorb(metal::CommandGraph &graph, metal::MetalBuffer q, metal::MetalBuffer weights,
                       metal::MetalBuffer queries, std::span<const kv::ChunkedPrefillParams> sequences,
                       const AttentionRows &rows, kv::Layout layout) {
  if (layout.kvHeads != 1 || layout.headDimension != kLatent)
    throw std::invalid_argument("the MLA absorb takes the one-head latent layout");
  const CommandRows command = requireCommand(sequences, rows, layout);
  requireBytes(q, uint64_t{rows.rows} * kHeads * kNope * sizeof(uint16_t), "MLA q");
  requireBytes(weights, kWeightsBytes, "MLA K expansion");
  // The staged queries the sparse split reads, of the last sequence's bound.
  requireBytes(queries, command.rowBytes(uint64_t{kHeads} * kLatent, command.last.chunk_tokens), "MLA queries");
  graph.add("glm_mla_absorb",
            {std::move(q), std::move(weights), std::move(queries), rows.layout},
            rowParams(sequences, command, rows, {}), {kHeads, command.mostRows, sequences.size()}, {kLatent, 1, 1});
}

void GlmMla::addExpand(metal::CommandGraph &graph, metal::MetalBuffer hidden, metal::MetalBuffer weights,
                       metal::MetalBuffer out, uint32_t rows) {
  if (!rows) throw std::invalid_argument("invalid MLA expand rows");
  requireBytes(hidden, uint64_t{rows} * kHeads * kLatent * sizeof(uint16_t), "MLA hidden");
  requireBytes(weights, kWeightsBytes, "MLA V expansion");
  requireBytes(out, uint64_t{rows} * kHeads * kNope * sizeof(uint16_t), "MLA expanded");
  graph.add("glm_mla_expand", {std::move(hidden), std::move(weights), std::move(out)}, rows,
            {kHeads, rows, 1}, {kNope, 1, 1});
}

} // namespace splash::ops
