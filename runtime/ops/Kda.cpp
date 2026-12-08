#include "ops/Kda.hpp"

#include "metal/abi/ExecutionGeometry.h"
#include "metal/abi/GDN.h"
#include "metal/abi/GlmKda.h"
#include "metal/abi/VerifyTree.h"
#include "ops/BufferExtent.hpp"
#include "ops/LaneBindings.hpp"
#include "ops/StateCodec.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace splash::ops {
namespace {

// The output head order and gate (GDNGatePrefillParams::flags).
uint32_t headFlags(KdaShape shape, GdnHeadOrder order) noexcept {
  return (order == GdnHeadOrder::Tiled ? GDN_TILED_HEADS : 0u) | (shape.sigmoidGate ? GDN_SIGMOID_GATE : 0u);
}

// The KDA kernels hold a lane's block and its pending path at
// SPLASH_GDN_NARROW_ROWS rows at most: the per-channel decay gates double a
// block's threadgroup memory, so there is no _r16 variant as the GDN's.
static_assert(SPLASH_GDN_NARROW_ROWS < SPLASH_TARGET_VERIFY_ROWS,
              "the KDA kernels hold narrow blocks alone");

// The one compiled KDA shape (kernels/prefill/glm_kda.metal,
// kernels/decode/glm_kda.metal), GLM-5.3-Flash's, and its kernels' names.
// Its norms load as F32 from its GGUFs, so the gate and decode entries are
// the _f32 ones alone (normKernel).
constexpr KdaShape kCompiledKda{64, 64, 128, 24576, 41024};

void requireCompiledKda(const KdaShape &shape) {
  KdaShape geometry = shape;
  geometry.lowerBound = kCompiledKda.lowerBound;
  if (!shape.valid() || !(geometry == kCompiledKda))
    throw std::invalid_argument("unsupported compiled KDA shape");
}

uint64_t valueWidth(const KdaShape &shape) { return uint64_t{shape.valueHeads} * shape.headDimension; }
// One layer's carried convolution rows and recurrent state, a head dimension
// square per value head.
uint64_t carriedBytes(const KdaShape &shape) {
  return uint64_t{SPLASH_GDN_CONVOLUTION_TAPS - 1} * shape.convolutionDimension * 2;
}
uint64_t recurrentBytes(const KdaShape &shape, GdnStateFormat format) {
  return valueWidth(shape) * shape.headDimension * elementBytes(format);
}

// A bf16 state's kernels are the fp32 state's with _bf16_state appended.
std::string stateKernel(std::string name, GdnStateFormat format) {
  if (format == GdnStateFormat::BFloat16)
    name += "_bf16_state";
  return name;
}

// The values of a row of the packed projection the kernels read: its q, k
// and v convolution inputs, z (the output gate's input), beta per value
// head, then f (the decay gates' inputs) per channel.
uint64_t packedValues(const KdaShape &shape) {
  return shape.convolutionDimension + 2 * valueWidth(shape) + shape.valueHeads;
}
// The bytes of `rows` packed rows, to the last row's last value read.
uint64_t packedBytes(const KdaShape &shape, uint64_t rows) {
  return rowBytes(rows, shape.packedWidth, packedValues(shape), 2);
}

// The convolution weights of every channel, the a_scale of every key head
// and the F32 time bias of every channel.
void requireMixerWeights(const KdaShape &shape, const metal::MetalBuffer &convolution,
                         const metal::MetalBuffer &decay, const metal::MetalBuffer &timeBias) {
  requireBytes(convolution, uint64_t{shape.convolutionDimension} * SPLASH_GDN_CONVOLUTION_TAPS * 2,
               "KDA convolution weight");
  requireBytes(decay, uint64_t{shape.keyHeads} * sizeof(float), "KDA decay weight");
  requireBytes(timeBias, valueWidth(shape) * sizeof(float), "KDA time bias");
}

// The fp32 decay of every channel and bf16 beta of every value head of
// `rows` rows.
void requireGates(const KdaShape &shape, uint64_t rows, const metal::MetalBuffer &decay,
                  const metal::MetalBuffer &beta) {
  requireBytes(decay, rows * valueWidth(shape) * sizeof(float), "KDA decay");
  requireBytes(beta, rows * shape.valueHeads * 2, "KDA beta");
}

// The bytes of a state cell to the end of layer `layer`'s state.
uint64_t stateBytes(const KdaShape &shape, GdnStateStrides strides, uint32_t layer) {
  return std::max(uint64_t{layer} * strides.convolutionLayerBytes + carriedBytes(shape),
                  strides.convolutionStateBytes + uint64_t{layer} * strides.recurrentLayerBytes +
                      recurrentBytes(shape, strides.format));
}

// Each running lane's current and next state cells reach the end of layer
// `layer`'s state.
void requireStates(const KdaShape &shape, GdnStateStrides strides, uint32_t layer, uint32_t lanes,
                   std::span<const metal::MetalBuffer> current, std::span<const metal::MetalBuffer> next) {
  const uint64_t bytes = stateBytes(shape, strides, layer);
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    requireBytes(current[lane], bytes, "KDA current state");
    requireBytes(next[lane], bytes, "KDA next state");
  }
}

} // namespace

void Kda::addPrefill(metal::CommandGraph &graph, const metal::MetalBackend &backend,
                     KdaPrefillBuffers buffers, KdaShape shape, uint32_t tokens,
                     GdnStateFormat state, GdnHeadOrder order,
                     std::span<const GdnPrefillCapture> captures, bool codes) {
  if (!tokens || !validFormat(state))
    throw std::invalid_argument("invalid KDA prefill geometry");
  requireCompiledKda(shape);
  const std::string gate = normKernel("prefill_kda_gate", buffers.mixerNorm, shape.headDimension);
  const uint64_t keyWidth = uint64_t{shape.keyHeads} * shape.headDimension;
  const uint64_t keyRows = tokens * keyWidth * 2;
  const uint64_t valueRows = tokens * valueWidth(shape) * 2;
  requireBytes(buffers.packed, packedBytes(shape, tokens), "KDA packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.convolutionIn, carriedBytes(shape), "KDA convolution state");
  requireBytes(buffers.convolutionOut, carriedBytes(shape), "KDA next convolution state");
  requireBytes(buffers.queries, keyRows, "KDA query");
  requireBytes(buffers.keys, keyRows, "KDA key");
  requireBytes(buffers.values, valueRows, "KDA value");
  requireGates(shape, tokens, buffers.decay, buffers.beta);
  requireBytes(buffers.recurrentIn, recurrentBytes(shape, state), "KDA recurrent state");
  requireBytes(buffers.recurrentOut, recurrentBytes(shape, state), "KDA next recurrent state");
  requireBytes(buffers.recurrentRows, valueRows, "KDA recurrent row");
  requireBytes(buffers.hidden, valueRows, "KDA hidden");
  // One layer's codes (ops::StateCodec), or its state as it is.
  const StateCodecShape codec{1,
                              shape.valueHeads * shape.headDimension,
                              shape.headDimension,
                              recurrentBytes(shape, state),
                              codes ? state_codec_layer_bytes(shape.valueHeads * shape.headDimension,
                                                              shape.headDimension)
                                    : recurrentBytes(shape, state),
                              state};
  uint32_t previous = 0;
  for (const GdnPrefillCapture &capture : captures) {
    if (capture.tokens <= previous || capture.tokens > tokens)
      throw std::invalid_argument("KDA prefill captures are not ascending within its rows");
    previous = capture.tokens;
    if (capture.tokens < tokens)
      requireBytes(capture.convolution, carriedBytes(shape), "KDA captured convolution state");
    requireBytes(capture.recurrent, codec.codesLayerBytes, "KDA captured recurrent codes");
  }
  const bool endCapture = !captures.empty() && captures.back().tokens == tokens;
  const size_t runs = captures.size() - (endCapture ? 1 : 0) + 1;
  const std::string scan = stateKernel("prefill_kda_scan", state);
  metal::MetalBuffer convolution = buffers.convolutionIn;
  metal::MetalBuffer recurrent = buffers.recurrentIn;
  const metal::MetalBuffer recurrentOut = buffers.recurrentOut;
  uint32_t begin = 0;
  for (size_t index = 0; index < runs; ++index) {
    const bool last = index + 1 == runs;
    const uint32_t end = last ? tokens : captures[index].tokens;
    const metal::MetalBuffer convolutionOut = last ? buffers.convolutionOut : captures[index].convolution;
    // The run's rows of a buffer whose rows are `stride` values of `bytes`
    // bytes apart, to the last row's `width` values the kernels read.
    const auto rows = [&](const metal::MetalBuffer &buffer, uint64_t stride, uint64_t width, uint64_t bytes) {
      return backend.view(buffer, begin * stride * bytes, rowBytes(end - begin, stride, width, bytes));
    };
    const metal::MetalBuffer queries = rows(buffers.queries, keyWidth, keyWidth, 2);
    const metal::MetalBuffer keys = rows(buffers.keys, keyWidth, keyWidth, 2);
    const metal::MetalBuffer values = rows(buffers.values, valueWidth(shape), valueWidth(shape), 2);
    const metal::MetalBuffer decay = rows(buffers.decay, valueWidth(shape), valueWidth(shape), sizeof(float));
    const metal::MetalBuffer beta = rows(buffers.beta, shape.valueHeads, shape.valueHeads, 2);
    const KdaPrefillParams params{{end - begin}, shape.lowerBound};
    graph.add("prefill_kda_prepare",
              {rows(buffers.packed, shape.packedWidth, packedValues(shape), 2), buffers.convolutionWeights,
               convolution, convolutionOut, queries, keys, values, buffers.decayWeights, buffers.timeBias, decay,
               beta},
              params, {uint64_t{end - begin} * shape.keyHeads, 1, 1}, {shape.headDimension, 1, 1});
    // A threadgroup loads the rows it carries before it stores them, and no
    // other one reads or writes those rows, so a run continues in place.
    const GDNPrefillParams scanParams{end - begin};
    graph.add(scan,
              {queries, keys, values, decay, beta, recurrent, recurrentOut,
               rows(buffers.recurrentRows, valueWidth(shape), valueWidth(shape), 2)},
              scanParams, {uint64_t{shape.valueHeads} * shape.headDimension / SPLASH_GDN_SCAN_STATE_ROWS, 1, 1},
              {SPLASH_GDN_SCAN_THREADS, 1, 1});
    if (index < captures.size() && captures[index].tokens == end) {
      if (codes)
        StateCodec::addQuantize(graph, recurrentOut, captures[index].recurrent, codec);
      else
        StateCodec::addCopy(graph, recurrentOut, captures[index].recurrent, codec);
    }
    convolution = convolutionOut;
    recurrent = recurrentOut;
    begin = end;
  }
  graph.add(gate, {buffers.recurrentRows, buffers.packed, buffers.mixerNorm.buffer, buffers.hidden},
            GDNGatePrefillParams{headFlags(shape, order)}, {uint64_t{tokens} * shape.valueHeads, 1, 1},
            {128, 1, 1});
}

PreparedInput Kda::addDecode(metal::CommandGraph &graph, KdaDecodeBuffers buffers,
                             KdaShape shape, uint32_t layer,
                             GdnStateStrides state, GdnHeadOrder order, LinearInput input) {
  const uint32_t lanes = static_cast<uint32_t>(buffers.tapes.size());
  // Each lane holds 1 to laneCap of the step's rows.
  if (!lanes || lanes > SPLASH_MAXIMUM_BATCH_WIDTH || !state.valid() || !buffers.laneCap ||
      buffers.laneCap > SPLASH_TARGET_VERIFY_ROWS || buffers.rows < lanes)
    throw std::invalid_argument("invalid KDA decode geometry");
  requireCompiledKda(shape);
  KdaDecodeBatchParams params{{headFlags(shape, order),
                               layer,
                               state.convolutionLayerBytes,
                               state.recurrentLayerBytes,
                               state.convolutionStateBytes,
                               {},
                               {},
                               {}},
                              shape.lowerBound};
  const uint32_t rows = buffers.rows;
  requireBytes(buffers.packed, packedBytes(shape, rows), "KDA packed");
  requireMixerWeights(shape, buffers.convolutionWeights, buffers.decayWeights, buffers.timeBias);
  requireBytes(buffers.hidden, uint64_t{rows} * valueWidth(shape) * 2, "KDA hidden");
  requireBytes(buffers.tree, uint64_t{rows} * sizeof(SplashTreeRow), "KDA tree rows");
  requireBytes(buffers.laneRows, uint64_t{lanes} * sizeof(SplashLaneRows), "KDA lane rows");
  // Each lane reads its pending rows' tape of this layer and writes its
  // step's; no step's tape may overlap a tape another lane, or the step's own
  // lane, reads or writes.
  const uint64_t tapeBytes = kdaTapeLayerBytes(shape);
  // Validate the complete layer extent before adding the slot offset. An
  // overflowing offset could otherwise wrap past both the overlap and
  // buffer-extent checks below.
  const uint64_t layerOffset = uint64_t{layer} * tapeBytes;
  const uint64_t lastSlot = std::numeric_limits<uint64_t>::max() - layerOffset - tapeBytes;
  const auto overlaps = [&](uint64_t a, uint64_t b) { return a < b + tapeBytes && b < a + tapeBytes; };
  // A kernel holds every row of a lane's block and of its pending path, at
  // SPLASH_GDN_NARROW_ROWS at most (there is no _r16 variant).
  uint32_t most = buffers.laneCap;
  for (uint32_t lane = 0; lane < lanes; ++lane) {
    const GdnTapeLane &tape = buffers.tapes[lane];
    most = std::max(most, static_cast<uint32_t>(std::popcount(tape.pendingPath)));
    if (tape.pendingSlot > lastSlot || tape.stepSlot > lastSlot)
      throw std::invalid_argument("invalid KDA decode tape");
    params.batch.pending_tape[lane] = tape.pendingSlot + layerOffset;
    params.batch.step_tape[lane] = tape.stepSlot + layerOffset;
    params.batch.pending_path[lane] = tape.pendingPath;
    // A pending path holds rows of a step, its anchor's first.
    if ((tape.pendingPath && !(tape.pendingPath & 1)) || tape.pendingPath >> SPLASH_TARGET_VERIFY_ROWS ||
        params.batch.pending_tape[lane] % 16 || params.batch.step_tape[lane] % 16)
      throw std::invalid_argument("invalid KDA decode tape");
    for (uint32_t other = 0; other <= lane; ++other)
      if (overlaps(params.batch.step_tape[lane], params.batch.pending_tape[other]) ||
          overlaps(params.batch.step_tape[other], params.batch.pending_tape[lane]) ||
          (other != lane && overlaps(params.batch.step_tape[lane], params.batch.step_tape[other])))
      throw std::invalid_argument("invalid KDA decode tape");
    requireBytes(buffers.tape, std::max(params.batch.pending_tape[lane], params.batch.step_tape[lane]) + tapeBytes,
                 "KDA tape");
  }
  if (most > SPLASH_GDN_NARROW_ROWS)
    throw std::invalid_argument("KDA decode blocks are SPLASH_GDN_NARROW_ROWS at most");
  // The widest production dispatch: two inputs, two states per lane, seven
  // tensors and two scratch buffers.
  static_assert(2 + 2 * SPLASH_MAXIMUM_BATCH_WIDTH + 7 + 2 <= metal::kInlineBufferBindings,
                "KDA decode bindings outgrow the inline binding capacity");
  metal::BufferList bindings{buffers.packed, buffers.convolutionWeights};
  const bool prepare = input != LinearInput::Plain;
  if (prepare)
    requireTableScratch(buffers.linearScratch, input, shape.valueHeads * shape.headDimension, rows);
  appendLaneBindings(bindings, buffers.currentStates, buffers.nextStates);
  requireStates(shape, state, layer, lanes, buffers.currentStates, buffers.nextStates);
  bindings.insert(bindings.end(), {buffers.tape, buffers.decayWeights, buffers.timeBias, buffers.mixerNorm.buffer,
                                   buffers.hidden, buffers.tree, buffers.laneRows});
  if (prepare)
    bindings.insert(bindings.end(), {buffers.linearScratch.input, buffers.linearScratch.sums});
  const std::string name = std::string("verify_kda_fused") + tableSuffix(input);
  graph.add(stateKernel(normKernel(name, buffers.mixerNorm, shape.headDimension), state.format),
            std::move(bindings), params, {shape.valueHeads, lanes, 1});
  if (!prepare) return {};
  return {buffers.hidden, input};
}

void Kda::addFold(metal::CommandGraph &graph, GdnFoldBuffers buffers, KdaShape shape,
                  uint32_t layers, uint32_t rows, GdnStateStrides state, uint64_t codesLayerBytes,
                  bool codesFolded) {
  const uint64_t codes = codesFolded
                             ? state_codec_layer_bytes(shape.valueHeads * shape.headDimension, shape.headDimension)
                             : state.recurrentLayerBytes;
  if (!layers || !rows || rows > SPLASH_TARGET_VERIFY_ROWS || !state.valid() || buffers.stepSlot % 16 ||
      codesLayerBytes < codes)
    throw std::invalid_argument("invalid KDA fold geometry");
  requireCompiledKda(shape);
  const uint64_t tapeBytes = uint64_t{layers} * kdaTapeLayerBytes(shape);
  if (buffers.stepSlot > std::numeric_limits<uint64_t>::max() - tapeBytes)
    throw std::invalid_argument("invalid KDA fold tape");
  requireBytes(buffers.tape, buffers.stepSlot + tapeBytes, "KDA tape");
  requireBytes(buffers.retainedRows, sizeof(uint32_t), "KDA retained rows");
  requireBytes(buffers.state, stateBytes(shape, state, layers - 1), "KDA state");
  // The cached cell keeps the lane cell's convolution rows where they are.
  requireBytes(buffers.fold,
               std::max(uint64_t{layers - 1} * state.convolutionLayerBytes + carriedBytes(shape),
                        state.convolutionStateBytes + uint64_t{layers - 1} * codesLayerBytes + codes),
               "KDA folded state");
  const GDNFoldParams params{state.convolutionLayerBytes, state.recurrentLayerBytes,
                             state.convolutionStateBytes, codesLayerBytes, buffers.stepSlot, rows, 0};
  graph.add(stateKernel(codesFolded ? "verify_kda_fold" : "verify_kda_fold_exact", state.format),
            {std::move(buffers.state), std::move(buffers.fold), std::move(buffers.tape),
             std::move(buffers.retainedRows)},
            params, {shape.valueHeads, layers, 1});
}

uint64_t kdaTapeLayerBytes(const KdaShape &shape) noexcept {
  return kda_tape_layer_bytes(shape.convolutionDimension,
                              (shape.keyHeads + shape.valueHeads) * shape.headDimension,
                              shape.valueHeads * shape.headDimension,
                              shape.valueHeads);
}

} // namespace splash::ops
