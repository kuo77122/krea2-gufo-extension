#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "hip/runtime.hpp"

namespace khip = gufo::models::krea2::hip;
namespace {

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

std::uint16_t Round(float v) {
  const auto b = std::bit_cast<std::uint32_t>(v);
  return (b + 32767 + ((b >> 16) & 1)) >> 16;
}

float Float(std::uint16_t v) {
  return std::bit_cast<float>(std::uint32_t(v) << 16);
}

template<class T>
struct Buffer {
  T* data{};
  std::size_t size;
  explicit Buffer(std::size_t n) : size(n) {
    Check(hipMalloc(&data, n * sizeof(T)));
  }
  ~Buffer() { (void)hipFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void Upload(const std::vector<T>& v) {
    Check(hipMemcpy(data, v.data(), size * sizeof(T), hipMemcpyHostToDevice));
  }
  std::vector<T> Download() const {
    std::vector<T> v(size);
    Check(hipMemcpy(v.data(), data, size * sizeof(T), hipMemcpyDeviceToHost));
    return v;
  }
};

void Verify(int rows, int channels) {
  constexpr int cols = 512;
  std::vector<std::int8_t> weight(channels * cols), up(channels * cols);
  std::vector<float> ws(channels), us(channels);
  for (int i = 0; i < channels; ++i) {
    ws[i] = float(1 + i % 7) / 4096;
    us[i] = float(1 + i % 3) / 2048;
    for (int k = 0; k < cols; ++k) {
      weight[i * cols + k] = ((i * 17 + k * 13 + (i ^ k)) % 255) - 128;
      up[i * cols + k] = ((i * 11 - k * 17 + (i & k)) & 127) - 64;
    }
  }
  std::vector<std::uint16_t> input(rows * cols), rotation(input.size());
  std::vector<std::int8_t> q(input.size());
  std::vector<float> xs(rows);
  for (int r = 0; r < rows; ++r) {
    for (int k = 0; k < cols; ++k)
      input[r * cols + k] = Round(r == 0 ? 0 :
          float(((r * 13 + k * 53 + (r & k)) & 127) - 63) / 64);
    float amax = 0;
    for (int k = 0; k < cols; ++k) {
      float sum = 0;
      for (int t = 0; t < 256; ++t) {
        const unsigned mask = (k ^ t) & 255;
        const auto negatives = std::popcount((mask & (mask >> 1)) & 0x55U);
        const float v = Float(input[r * cols + (k & ~255) + t]);
        sum += (negatives % 2) ? -v : v;
      }
      rotation[r * cols + k] = Round(sum / 16);
      amax = std::max(amax, std::abs(Float(rotation[r * cols + k])));
    }
    xs[r] = std::max(amax / 127, 1e-30F);
    for (int k = 0; k < cols; ++k)
      q[r * cols + k] = static_cast<std::int8_t>(std::clamp(std::nearbyint(
          Float(Round(Float(rotation[r * cols + k]) / Float(Round(xs[r]))))),
          -128.0F, 127.0F));
  }

  Buffer<std::uint16_t> x(input.size()), rotated(input.size()), y(rows * channels),
      gated(rows * channels);
  Buffer<std::int8_t> raw(weight.size()), g(weight.size()), u(up.size()), a(q.size());
  Buffer<float> w_scale(ws.size()), u_scale(us.size()), x_scale(xs.size());
  x.Upload(input);
  w_scale.Upload(ws);
  u_scale.Upload(us);
  raw.Upload(weight);
  khip::PackInt8(raw.data, g.data, channels, cols, nullptr);
  raw.Upload(up);
  khip::PackInt8(raw.data, u.data, channels, cols, nullptr);
  khip::RotateConvRot256(x.data, rotated.data, rows, cols, nullptr);
  khip::QuantizePackComfyInt8(rotated.data, a.data, x_scale.data, rows, cols, nullptr);
  if (!khip::DenseInt8(g.data, w_scale.data, a.data, x_scale.data, y.data,
                      rows, channels, cols, nullptr) ||
      !khip::DenseSwiGluInt8(g.data, w_scale.data, u.data, u_scale.data, a.data,
                            x_scale.data, gated.data, rows, channels, cols, nullptr))
    throw std::runtime_error("shape not supported by INT8 projection");
  Check(hipDeviceSynchronize());
  if (rotated.Download() != rotation)
    throw std::runtime_error("grouped Hadamard differs from CPU reference");
  const auto packed = a.Download();
  const auto scales = x_scale.Download();
  const auto dense = y.Download();
  const auto swiglu = gated.Download();
  float max_dense = 0, max_swiglu = 0;
  for (int r = 0; r < rows; ++r) {
    if (std::abs(scales[r] - xs[r]) > xs[r] * 1e-6F)
      throw std::runtime_error("incorrect row scale");
    for (int k = 0; k < cols; ++k)
      if (packed[((k / 16) * rows + r) * 16 + k % 16] != q[r * cols + k])
        throw std::runtime_error("incorrect signed activation or pack layout");
    for (int i = 0; i < channels; ++i) {
      int sum_g = 0, sum_u = 0;
      for (int k = 0; k < cols; ++k) {
        sum_g += q[r * cols + k] * weight[i * cols + k];
        sum_u += q[r * cols + k] * up[i * cols + k];
      }
      const float gate = Float(Round(float(sum_g) * ws[i] * xs[r]));
      const float uv = Float(Round(float(sum_u) * us[i] * xs[r]));
      const float ref = Float(Round(Float(Round(gate / (1 + std::exp(-gate)))) * uv));
      const float err_dense = std::abs(gate - Float(dense[r * channels + i]));
      const float err_swiglu = std::abs(ref - Float(swiglu[r * channels + i]));
      max_dense = std::max(max_dense, err_dense);
      max_swiglu = std::max(max_swiglu, err_swiglu);
      if (!(err_dense <= std::abs(gate) / 128 && err_swiglu <= std::abs(ref) / 128))
        throw std::runtime_error("INT8 WMMA result differs by more than BF16 tolerance");
    }
  }
  std::cout << rows << 'x' << channels << " max abs error: dense=" << max_dense
            << ", SwiGLU=" << max_swiglu << '\n';
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || !devices)
    return 77;
  try {
    Verify(3, 256);
    Verify(32, 256);
    Verify(67, 384);
    Verify(128, 256);
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
