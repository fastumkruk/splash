#pragma once

// Parameter layouts of GLM-5.3-Flash's KDA linear-attention kernels
// (kernels/prefill/glm_kda.metal, kernels/decode/glm_kda.metal,
// ops/Kda.cpp): the GDN family's (metal/abi/GDN.h) with a decay gate per
// channel of a value head rather than a scalar per head, which GLM's
// gate_lower_bound floors before its sigmoid, and the L2 norm of q and k
// rather than their RMS norm.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#else
#include <stdint.h>
#endif

#include "metal/abi/GDN.h"

// A decode step's tape of one KDA layer (metal/abi/GDN.h's GDN tape): the
// rows' convolution inputs ([conv_dim] bf16), their k then v rows
// ([key_width + value_width] bf16), the decay gate of every channel
// ([value_width] fp32, GDN's scalar per value head) and beta ([value_heads]
// bf16).
inline constexpr uint64_t kda_tape_kv_offset(uint32_t conv_dim) {
  return gdn_tape_kv_offset(conv_dim);
}
inline constexpr uint64_t kda_tape_decay_offset(uint32_t conv_dim, uint32_t kv_width) {
  return gdn_tape_decay_offset(conv_dim, kv_width);
}
inline constexpr uint64_t kda_tape_beta_offset(uint32_t conv_dim, uint32_t kv_width, uint32_t value_width) {
  return kda_tape_decay_offset(conv_dim, kv_width) + uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_width * 4;
}
// One layer's tape, a multiple of 16 bytes.
inline constexpr uint64_t kda_tape_layer_bytes(uint32_t conv_dim, uint32_t kv_width, uint32_t value_width,
                                               uint32_t value_heads) {
  return (kda_tape_beta_offset(conv_dim, kv_width, value_width) +
          uint64_t(SPLASH_TARGET_VERIFY_ROWS) * value_heads * 2 + 15) /
         16 * 16;
}

// The parameters of a KDA dispatch, the GDN's with the layers' decay lower
// bound (kda_gate_lower_bound, -5 for GLM-5.3-Flash) appended: a dispatch's
// bindings carry one constant struct, so the KDA kernels take the combined
// one where the GDN's take theirs.
struct KdaPrefillParams {
  GDNPrefillParams prefill;
  float lower_bound;
};
struct KdaDecodeBatchParams {
  GDNDecodeBatchParams batch;
  float lower_bound;
};
