#include "ops/GlmMhc.hpp"

#include "metal/abi/GlmMhc.h"
#include "ops/BufferExtent.hpp"

#include <stdexcept>
#include <utility>

namespace splash::ops {
namespace {

// The fp32 values of `rows` rows of `streams` streams of `hidden` values.
uint64_t streamBytes(GlmMhcShape shape, uint64_t rows) {
  return rows * shape.streams * shape.hidden * sizeof(float);
}

void requireShape(GlmMhcShape shape, uint32_t rows) {
  if (!shape.valid() || !rows)
    throw std::invalid_argument("invalid mHC shape");
}

} // namespace

void GlmMhc::addFlatten(metal::CommandGraph &graph, metal::MetalBuffer streams,
                        metal::MetalBuffer flat, GlmMhcShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(streams, streamBytes(shape, rows), "mHC streams");
  // The fn projection's input rows, bf16 (the float projection's input).
  requireBytes(flat, rows * shape.streams * shape.hidden * sizeof(uint16_t), "mHC flat");
  graph.add("glm_mhc_flatten_norm", {std::move(streams), std::move(flat)},
            GlmMhcFlatParams{rows, shape.streams, shape.hidden}, {rows, 1, 1}, {256, 1, 1});
}

void GlmMhc::addGates(metal::CommandGraph &graph, GlmMhcGateBuffers buffers,
                      GlmMhcShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(buffers.streams, streamBytes(shape, rows), "mHC streams");
  requireBytes(buffers.mixes, rows * shape.mixes * sizeof(float), "mHC mixes");
  requireBytes(buffers.scale, 3 * sizeof(float), "mHC scale");
  requireBytes(buffers.base, shape.mixes * sizeof(float), "mHC base");
  requireBytes(buffers.mixed, rows * shape.hidden * 2, "mHC mixed");
  requireBytes(buffers.gates,
               rows * (shape.streams + shape.streams * shape.streams) * sizeof(float), "mHC gates");
  graph.add("glm_mhc_gates",
            {std::move(buffers.streams), std::move(buffers.mixes), std::move(buffers.scale),
             std::move(buffers.base), std::move(buffers.mixed), std::move(buffers.gates)},
            GlmMhcGateParams{rows, shape.streams, shape.hidden, shape.mixes, shape.epsilon,
                             shape.iterations},
            {rows, 1, 1}, {128, 1, 1});
}

void GlmMhc::addPost(metal::CommandGraph &graph, metal::MetalBuffer streams,
                     metal::MetalBuffer branch, metal::MetalBuffer gates,
                     GlmMhcShape shape, uint32_t rows) {
  requireShape(shape, rows);
  requireBytes(streams, streamBytes(shape, rows), "mHC streams");
  requireBytes(branch, rows * shape.hidden * 2, "mHC branch");
  requireBytes(gates, rows * (shape.streams + shape.streams * shape.streams) * sizeof(float),
               "mHC gates");
  graph.add("glm_mhc_post", {std::move(streams), std::move(branch), std::move(gates)},
            GlmMhcPostParams{rows, shape.streams, shape.hidden}, {rows, 1, 1}, {128, 1, 1});
}

} // namespace splash::ops
