#include "hip/bf16.hpp"
#include "hip/runtime.hpp"

namespace gufo::models::krea2::hip {
namespace {

using B = hip_bfloat16;

__global__ void ErSdeKernel(const B* x, const B* velocity, const float* noise,
                            float* history, float* derivative, B* out,
                            std::size_t count, ErSdeStep step) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float latent = float(x[i]);
  const float denoised = latent - step.sigma * float(velocity[i]);
  if (step.stage == 0) {
    out[i] = Bf16(denoised);
    return;
  }
  float value = step.latent * latent + step.denoised * denoised;
  if (step.stage >= 2) {
    const float d = (denoised - history[i]) * step.inv_dt;
    value += step.first * d;
    if (step.stage == 3)
      value += step.second * (d - derivative[i]);
    derivative[i] = d;
  }
  if (noise)
    value += step.noise * noise[i];
  history[i] = denoised;
  out[i] = Bf16(value);
}

}  // namespace

void ErSdeUpdate(const std::uint16_t* x, const std::uint16_t* velocity,
                 const float* noise, float* history, float* derivative,
                 std::uint16_t* output, std::size_t count, ErSdeStep step,
                 hipStream_t stream) {
  ErSdeKernel<<<(count + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const B*>(x), reinterpret_cast<const B*>(velocity),
      noise, history, derivative, reinterpret_cast<B*>(output), count, step);
}

}  // namespace gufo::models::krea2::hip
