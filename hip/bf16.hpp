#ifndef GUFO_MODELS_KREA2_HIP_BF16_HPP_
#define GUFO_MODELS_KREA2_HIP_BF16_HPP_

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace gufo::models::krea2::hip {

// Round-to-nearest-even FP32 -> BF16, preserving infinities and NaNs.
__device__ __forceinline__ hip_bfloat16 Bf16(float value) {
  const unsigned bits = __float_as_uint(value);
  const unsigned special = 0U - unsigned((bits & 0x7f800000U) == 0x7f800000U);
  const unsigned rounded = bits + 32767U + ((bits >> 16) & 1U);
  const unsigned preserved = bits | (unsigned((bits & 65535U) != 0) << 16);
  hip_bfloat16 result;
  result.data = ((rounded & ~special) | (preserved & special)) >> 16;
  return result;
}

__device__ __forceinline__ hip_bfloat16 SiluBf16(hip_bfloat16 input) {
  const float value = float(input);
  return Bf16(value / (1.0F + __expf(-value)));
}

__device__ __forceinline__ hip_bfloat16 SigmoidBf16(hip_bfloat16 input) {
  const float value = float(input);
  return Bf16(1.0F / (1.0F + __expf(-value)));
}

}  // namespace gufo::models::krea2::hip

#endif
