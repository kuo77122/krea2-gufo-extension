#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <bit>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>

#include "hip/bf16.hpp"
#include "hip/runtime.hpp"

namespace gufo::models::krea2::hip {
namespace {

using B = hip_bfloat16;

__device__ float Round(float x) { return static_cast<float>(Bf16(x)); }

template<bool Maximum>
__device__ float Reduce(float value, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = value;
  __syncthreads();
  if (tid < 128)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 128])
                          : shared[tid] + shared[tid + 128];
  __syncthreads();
  if (tid < 64)
    shared[tid] = Maximum ? fmaxf(shared[tid], shared[tid + 64])
                          : shared[tid] + shared[tid + 64];
  __syncthreads();
  value = tid < 32 ? (Maximum ? fmaxf(shared[tid], shared[tid + 32])
                              : shared[tid] + shared[tid + 32])
                   : 0;
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(value, stride, 32);
    if (tid < stride)
      value = Maximum ? fmaxf(value, peer) : value + peer;
  }
  if (tid == 0)
    shared[0] = value;
  __syncthreads();
  return shared[0];
}

__device__ float Sum(float value, float* shared) {
  return Reduce<false>(value, shared);
}

__device__ float WaveTree(float* p) {
#pragma unroll
  for (int j = 0; j < 4; j++)
    p[j] += p[j + 4];
#pragma unroll
  for (int j = 0; j < 2; j++)
    p[j] += p[j + 2];
  float sum = p[0] + p[1];
#pragma unroll
  for (int d = 16; d; d /= 2) {
    float v = __shfl_down(sum, d, 32);
    if (int(threadIdx.x % 32) < d)
      sum += v;
  }
  return __shfl(sum, 0, 32);
}

template<class T>
__device__ float WeightFloatValue(T x) {
  return static_cast<float>(x);
}

template<>
__device__ float WeightFloatValue(__half x) {
  return __half2float(x);
}

template<class T>
__global__ void FloatToBf16(const T* x, B* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = Bf16(WeightFloatValue(x[i]));
}

template<class T>
__global__ void WeightToFloat(const T* x, float* y, std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = WeightFloatValue(x[i]);
}

__global__ void ScaledE4M3ToBf16(const std::uint8_t* x, B* y,
                                std::size_t n, float scale) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const unsigned v = x[i];
  const int exp = (v >> 3) & 15, mantissa = v & 7;
  const float mag = exp == 15 && mantissa == 7
                        ? __uint_as_float(0x7fc00000U)
                        : exp ? ldexpf(float(8 + mantissa), exp - 10)
                              : ldexpf(float(mantissa), -9);
  y[i] = Bf16((v & 128 ? -mag : mag) * scale);
}

// [C_out * C_in, k_t, k_h * k_w] to [C_out * C_in, k_h * k_w].
template<class T>
__global__ void ExtractTemporalSlice(const T* src, B* dst, int k_t,
                                     int t_slice, int hw, std::size_t total_out) {
  const auto idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_out)
    return;
  const std::size_t pair = idx / hw;
  const int pos = static_cast<int>(idx % hw);
  dst[idx] = Bf16(WeightFloatValue(src[(pair * k_t + t_slice) * hw + pos]));
}

__global__ void FillWeightScale(float* scales, float scale, int rows) {
  const auto i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < static_cast<unsigned>(rows))
    scales[i] = scale;
}

__global__ void AddLoraResidual(B* out, const B* delta, float scale,
                                int out_cols, int patch_rows, int base_row,
                                std::size_t n) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const auto target = (i / patch_rows) * out_cols + base_row + i % patch_rows;
    out[target] = Bf16(float(out[target]) + scale * float(delta[i]));
  }
}

__global__ void SwiGluRowMajor(const B* gate, const B* up, B* out, std::size_t n) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = Bf16(float(SiluBf16(gate[i])) * float(up[i]));
}

template<bool Convolution>
__global__ void Bias(const float* x, const B* bias, B* y, int cols,
                     std::size_t n) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float product = Convolution ? Round(x[i]) : x[i];
    y[i] = Bf16(product + float(bias[i % cols]));
  }
}

template<bool Silu>
__global__ void NormKernel(const B* x, B* y, const B* w, const B* bias,
                           int cols, int kind, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float value = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
      value += float(x[offset + c]);
    mean = Sum(value, scratch) / cols;
    __syncthreads();
  }
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) - mean;
    square += v * v;
  }
  const float sum = Sum(square, scratch);
  const float inv = kind == static_cast<int>(Norm::kVae)
                        ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                        : rsqrtf(sum / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms)) {
      v *= 1.0F + float(w[c]);
    } else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(static_cast<float>(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu)
      v = float(SiluBf16(Bf16(v)));
    y[offset + c] = Bf16(v);
  }
}

template<bool Silu>
__global__ void WaveNorm(const B* x, B* y, const B* w, const B* bias, int rows,
                         int cols, int kind, float eps) {
  const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  const std::size_t offset = static_cast<std::size_t>(row) * cols;
  float mean = 0;
  if (kind == static_cast<int>(Norm::kLayer)) {
    float partial[8]{};
#pragma unroll
    for (int j = 0; j < 8; j++)
      for (int c = lane + j * 32; c < cols; c += 256)
        partial[j] += float(x[offset + c]);
    mean = WaveTree(partial) / cols;
  }
  float partial[8]{};
#pragma unroll
  for (int j = 0; j < 8; j++)
    for (int c = lane + j * 32; c < cols; c += 256) {
      const float v = float(x[offset + c]) - mean;
      partial[j] += v * v;
    }
  const float sum = WaveTree(partial);
  const float inv = kind == static_cast<int>(Norm::kVae)
                        ? 1.0F / fmaxf(sqrtf(sum), 1e-12F)
                        : rsqrtf(sum / cols + eps);
  for (int c = lane; c < cols; c += 32) {
    float v = (float(x[offset + c]) - mean) * inv;
    if (kind == static_cast<int>(Norm::kRms)) {
      v = Round(v);
      if (w)
        v *= float(w[c]);
    } else if (kind == static_cast<int>(Norm::kZeroRms)) {
      v *= 1.0F + float(w[c]);
    } else if (kind == static_cast<int>(Norm::kVae)) {
      v = Round(Round(v) * sqrtf(static_cast<float>(cols)));
      if (w)
        v = Round(v * float(w[c]));
    } else {
      if (w)
        v *= float(w[c]);
      if (bias)
        v += float(bias[c]);
    }
    if constexpr (Silu)
      v = float(SiluBf16(Bf16(v)));
    y[offset + c] = Bf16(v);
  }
}

// Krea 2 exact FP32-weight zero-centered RMSNorm:
// F.rms_norm(x.float(), (dim,), weight=w_fp32 + 1.0, eps=eps).to(bf16)
__global__ void ZeroRmsFloatWeightKernel(const B* x, B* y, const float* w,
                                         int cols, float eps) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]);
    square += v * v;
  }
  const float inv = rsqrtf(Sum(square, scratch) / cols + eps);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float v = float(x[offset + c]) * inv * (1.0F + w[c]);
    y[offset + c] = Bf16(v);
  }
}

// Wave-level zero-centered RMSNorm with FP32 weights for head_dim=128 (text fusion).
__global__ void ZeroRmsFloatWeightWave128(const B* x, B* y, const float* w,
                                          int rows, float eps) {
  const int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows)
    return;
  const auto offset = static_cast<std::size_t>(row) * 128;
  float vals[4], partial[8]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    vals[j] = float(x[offset + lane + j * 32]);
    partial[j] = vals[j] * vals[j];
  }
  const float inv = rsqrtf(WaveTree(partial) / 128.0F + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = lane + j * 32;
    y[offset + c] = Bf16(vals[j] * inv * (1.0F + w[c]));
  }
}

// Fused Krea2RMSNorm (FP32 weight) + adaptive modulation:
// y = Bf16((1 + scale) * Bf16(x_norm) + shift)
// Optimized for cols=6144 (24 elements per thread in registers, single read of x).
__global__ void ZeroRmsModulate6144(const B* x, B* y, const float* w,
                                    const float* scale, const float* shift,
                                    float eps) {
  constexpr int cols = 6144;
  constexpr int kElems = cols / 256;  // 24
  __shared__ float scratch[256];
  const int lane = threadIdx.x;
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float vals[kElems];
  float square = 0;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const float v = float(x[offset + lane + i * 256]);
    vals[i] = v;
    square += v * v;
  }
  const float inv = rsqrtf(Sum(square, scratch) / cols + eps);
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int c = lane + i * 256;
    const float normed = Round(vals[i] * inv * (1.0F + w[c]));
    y[offset + c] = Bf16((1.0F + scale[c]) * normed + shift[c]);
  }
}

// Fused `h_out = h + gate * delta` AND `norm_out = (1+scale)*ZeroRms(h_out) + shift`
// for cols=6144 in one single pass (eliminates a full 51 MB activation round-trip).
__global__ void GateResidualZeroRmsModulate6144(
    const B* h, const B* delta, B* h_out, B* norm_out, const float* gate,
    const float* w, const float* scale, const float* shift, float eps) {
  constexpr int cols = 6144;
  constexpr int kElems = cols / 256;  // 24
  __shared__ float scratch[256];
  const int lane = threadIdx.x;
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float vals[kElems];
  float square = 0.0F;
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int c = lane + i * 256;
    const B hv = Bf16(float(h[offset + c]) + gate[c] * float(delta[offset + c]));
    h_out[offset + c] = hv;
    const float v = float(hv);
    vals[i] = v;
    square += v * v;
  }
  const float inv = rsqrtf(Sum(square, scratch) / cols + eps);
#pragma unroll
  for (int i = 0; i < kElems; ++i) {
    const int c = lane + i * 256;
    const float normed = Round(vals[i] * inv * (1.0F + w[c]));
    norm_out[offset + c] = Bf16((1.0F + scale[c]) * normed + shift[c]);
  }
}

__global__ void GateResidualKernel(const B* h, const B* delta,
                                   const float* gate, B* y, int rows,
                                   int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * cols;
  if (i >= total)
    return;
  const int c = static_cast<int>(i % cols);
  y[i] = Bf16(float(h[i]) + gate[c] * float(delta[i]));
}

__global__ void BlockModKernel(const B* temb_mod, const float* table,
                               float* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    out[i] = float(temb_mod[i]) + table[i];
}

__global__ void FinalModKernel(const B* temb, const float* table, float* out,
                               int cols) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < 2 * cols)
    out[i] = float(temb[i % cols]) + table[i];
}

// Fused Krea2RMSNorm (FP32 weight, 1+w, eps=1e-5) + Flux-style interleaved RoPE.
// When HeadMajor=true, writes directly in [heads, rows, 128] layout!
template<bool HeadMajor>
__global__ void ZeroRmsRotary128Kernel(const B* x, B* y, const float* weight,
                                       const float* frequencies, int rows,
                                       int heads, float epsilon) {
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= rows * heads)
    return;
  const int token = row / heads;
  const int head = row % heads;
  const auto src_offset = static_cast<std::size_t>(row) * 128;
  const auto dst_offset =
      HeadMajor ? (static_cast<std::size_t>(head) * rows + token) * 128
                : src_offset;
  float values[4], partial[8]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    values[j] = float(x[src_offset + lane + j * 32]);
    partial[j] = values[j] * values[j];
  }
  const float inverse = rsqrtf(WaveTree(partial) / 128.0F + epsilon);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int channel = lane + j * 32;
    const float value = Round(values[j] * inverse * (1.0F + weight[channel]));
    const float other = __shfl_xor(value, 1, 32);
    const int pair = token * 128 + (channel & ~1);
    const float cosine = frequencies[pair], sine = frequencies[pair + 1];
    y[dst_offset + channel] = Bf16(lane % 2 ? value * cosine + other * sine
                                            : value * cosine - other * sine);
  }
}

__global__ void Elementwise(const B* x, const B* other, B* y, std::size_t n,
                            int op, float scalar) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const float a = float(x[i]);
  float value = a;
  if (op == 0)
    value = float(SiluBf16(x[i]));
  else if (op == 1)
    value = 0.5F * a *
            (1.0F + tanhf(0.7978845608028654F * (a + 0.044715F * a * a * a)));
  else if (op == 2)
    value = 0.5F * a * (1.0F + erff(a * 0.7071067811865475F));
  else if (op == 3)
    value = float(SigmoidBf16(x[i]));
  else if (op == 4)
    value = float(SiluBf16(x[i])) * float(other[i]);
  else if (op == 5)
    value = a + float(other[i]);
  else if (op == 6)
    value = a + Round(scalar * float(other[i]));
  else if (op == 7) {
    // True CFG: negative + scale * (positive - negative)
    const float negative = float(other[i]);
    value = negative + scalar * (a - negative);
  } else if (op == 8)
    value = scalar * a + (1.0F - scalar) * float(other[i]);
  else if (op == 9)
    value = a * float(SigmoidBf16(other[i]));
  y[i] = Bf16(value);
}

__global__ void Rotary(const B* x, B* y, const float* frequencies, int rows,
                       int heads, int dim, int mode) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * heads * dim / 2)
    return;
  const int half = dim / 2;
  const int pair = i % half;
  const int row = i / (half * heads);
  const auto base = (i / half) * dim;
  const auto left = base + (mode == 0 ? pair * 2 : pair);
  const auto right = mode == 0 ? left + 1 : left + half;
  float c = frequencies[(static_cast<std::size_t>(row) * half + pair) * 2];
  float s = frequencies[(static_cast<std::size_t>(row) * half + pair) * 2 + 1];
  const float a = float(x[left]), b = float(x[right]);
  if (mode == 2) {
    c = Round(c);
    s = Round(s);
    y[left] = Bf16(Round(a * c) - Round(b * s));
    y[right] = Bf16(Round(b * c) + Round(a * s));
  } else {
    y[left] = Bf16(a * c - b * s);
    y[right] = Bf16(b * c + a * s);
  }
}

__global__ void HeadLayout(const B* x, B* y, int rows, int heads, int kv_heads,
                           int dim, bool inverse) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(rows) * heads * dim)
    return;
  const int d = i % dim, row = (i / dim) % rows, head = i / (dim * rows);
  if (inverse)
    y[(static_cast<std::size_t>(row) * heads + head) * dim + d] = x[i];
  else
    y[i] = x[(static_cast<std::size_t>(row) * kv_heads +
              head / (heads / kv_heads)) *
                 dim +
             d];
}

template<bool Inverse>
__global__ void HeadLayout128(const B* x, B* y, int rows, int heads,
                              int kv_heads) {
  __shared__ __align__(16) B tile[8 * 8 * 128];
  const int row_start = blockIdx.y * 8, head_start = blockIdx.x * 8;
#pragma unroll
  for (int i = threadIdx.x * 8; i < 8 * 8 * 128; i += 256 * 8) {
    const int major = i / (8 * 128), minor = i / 128 % 8, d = i % 128;
    const int row = row_start + (Inverse ? minor : major);
    const int head = head_start + (Inverse ? major : minor);
    uint4 value{};
    if (row < rows && head < heads) {
      const auto index =
          Inverse ? (static_cast<std::size_t>(head) * rows + row) * 128 + d
                  : (static_cast<std::size_t>(row) * kv_heads +
                     head / (heads / kv_heads)) *
                            128 +
                        d;
      value = *reinterpret_cast<const uint4*>(x + index);
    }
    *reinterpret_cast<uint4*>(tile + i) = value;
  }
  __syncthreads();
#pragma unroll
  for (int i = threadIdx.x * 8; i < 8 * 8 * 128; i += 256 * 8) {
    const int major = i / (8 * 128), minor = i / 128 % 8, d = i % 128;
    const int row = row_start + (Inverse ? major : minor);
    const int head = head_start + (Inverse ? minor : major);
    if (row < rows && head < heads) {
      const auto value =
          *reinterpret_cast<const uint4*>(tile + (minor * 8 + major) * 128 + d);
      const auto index =
          Inverse ? (static_cast<std::size_t>(row) * heads + head) * 128 + d
                  : (static_cast<std::size_t>(head) * rows + row) * 128 + d;
      *reinterpret_cast<uint4*>(y + index) = value;
    }
  }
}

__global__ void Softmax(const float* scores, float* probabilities, int kv_rows,
                        int query_count, int query_start, const int* limits,
                        float scale) {
  __shared__ float scratch[256];
  const auto row = blockIdx.x;
  const auto offset = static_cast<std::size_t>(row) * kv_rows;
  const int limit = limits ? limits[query_start + row % query_count] : kv_rows;
  float maximum = -INFINITY;
  for (int i = threadIdx.x; i < limit; i += blockDim.x)
    maximum = fmaxf(maximum, scores[offset + i] * scale);
  maximum = Reduce<true>(maximum, scratch);
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i < limit; i += blockDim.x)
    sum += expf(scores[offset + i] * scale - maximum);
  sum = Sum(sum, scratch);
  for (int i = threadIdx.x; i < kv_rows; i += blockDim.x)
    probabilities[offset + i] =
        i < limit ? expf(scores[offset + i] * scale - maximum) / sum : 0.0F;
}

// Batched short-sequence self-attention across the 12 tapped text layers.
// Each block (token, head) computes full 12x12 attention + sigmoid(gate) for
// head_dim=128 using 128 threads (one thread per head dimension).
__global__ void LayerwiseAttentionKernel(const B* q, const B* k, const B* v,
                                         const B* gate, B* out, int tokens,
                                         int layers, int heads) {
  const int d = threadIdx.x;  // 0..127
  const int head = blockIdx.x;
  const int token = blockIdx.y;
  if (token >= tokens || head >= heads || d >= 128)
    return;
  const int dim = heads * 128;
  __shared__ float k_s[16][128];
  __shared__ float v_s[16][128];
  __shared__ float red[128];

  for (int l = 0; l < layers; ++l) {
    const std::size_t idx =
        (static_cast<std::size_t>(token) * layers + l) * dim + head * 128 + d;
    k_s[l][d] = float(k[idx]);
    v_s[l][d] = float(v[idx]);
  }
  __syncthreads();

  constexpr float kScale = 0.08838834764831845F;  // 1 / sqrt(128)
  for (int ql = 0; ql < layers; ++ql) {
    const std::size_t q_idx =
        (static_cast<std::size_t>(token) * layers + ql) * dim + head * 128 + d;
    const float qv = float(q[q_idx]);
    float scores[16];
    float max_s = -INFINITY;
    for (int kl = 0; kl < layers; ++kl) {
      red[d] = qv * k_s[kl][d];
      __syncthreads();
      if (d < 64)
        red[d] += red[d + 64];
      __syncthreads();
      if (d < 32)
        red[d] += red[d + 32];
      __syncthreads();
      if (d < 16)
        red[d] += red[d + 16];
      __syncthreads();
      if (d < 8)
        red[d] += red[d + 8];
      __syncthreads();
      if (d < 4)
        red[d] += red[d + 4];
      __syncthreads();
      if (d < 2)
        red[d] += red[d + 2];
      __syncthreads();
      const float dot = (red[0] + red[1]) * kScale;
      __syncthreads();
      scores[kl] = dot;
      max_s = fmaxf(max_s, dot);
    }
    float sum_e = 0.0F;
    for (int kl = 0; kl < layers; ++kl) {
      scores[kl] = expf(scores[kl] - max_s);
      sum_e += scores[kl];
    }
    float acc = 0.0F;
    const float inv = 1.0F / sum_e;
    for (int kl = 0; kl < layers; ++kl)
      acc += (scores[kl] * inv) * v_s[kl][d];
    const float val = float(Bf16(acc)) * float(SigmoidBf16(gate[q_idx]));
    out[q_idx] = Bf16(val);
  }
}

__global__ void CopyTextLayerRow(const B* src, B* dst, int tokens, int layers,
                                 int layer_idx, int dim) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(tokens) * dim;
  if (i >= total)
    return;
  const int t = static_cast<int>(i / dim);
  const int d = static_cast<int>(i % dim);
  dst[(static_cast<std::size_t>(t) * layers + layer_idx) * dim + d] = src[i];
}

__global__ void ProjectTextLayersKernel(const B* x, const B* w, B* y,
                                        int tokens, int layers, int dim) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(tokens) * dim;
  if (i >= total)
    return;
  const int t = static_cast<int>(i / dim);
  const int d = static_cast<int>(i % dim);
  float acc = 0.0F;
  for (int l = 0; l < layers; ++l) {
    acc += float(w[l]) *
           float(x[(static_cast<std::size_t>(t) * layers + l) * dim + d]);
  }
  y[i] = Bf16(acc);
}

// Unpack [grid_h * grid_w, 64] (channel-major 2x2 patches: c*4 + py*2 + px)
// to NHWC [grid_h*2 * grid_w*2, 16] and apply x * stddev[c] + mean[c].
__global__ void UnpackScaleLatentsKernel(const B* packed, B* out,
                                         const float* mean, const float* stddev,
                                         int grid_h, int grid_w) {
  const int h = grid_h * 2, w = grid_w * 2;
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(h) * w * 16;
  if (i >= total)
    return;
  const int c = static_cast<int>(i % 16);
  const int pix = static_cast<int>(i / 16);
  const int y = pix / w, x = pix % w;
  const int gy = y / 2, gx = x / 2;
  const int py = y % 2, px = x % 2;
  const std::size_t src_idx =
      (static_cast<std::size_t>(gy) * grid_w + gx) * 64 + c * 4 + py * 2 + px;
  const float v = float(packed[src_idx]) * stddev[c] + mean[c];
  out[i] = Bf16(v);
}

// Scale (x - mean[c]) / stddev[c] and pack NHWC [grid_h*2 * grid_w*2, 16]
// into [grid_h * grid_w, 64] (c*4 + py*2 + px).
__global__ void ScalePackLatentsKernel(const B* unpacked, B* out,
                                       const float* mean, const float* stddev,
                                       int grid_h, int grid_w) {
  const int w = grid_w * 2;
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(grid_h) * grid_w * 64;
  if (i >= total)
    return;
  const int ch = static_cast<int>(i % 64);
  const int g = static_cast<int>(i / 64);
  const int gy = g / grid_w, gx = g % grid_w;
  const int c = ch / 4, py = (ch / 2) % 2, px = ch % 2;
  const int y = gy * 2 + py, x = gx * 2 + px;
  const std::size_t src_idx =
      (static_cast<std::size_t>(y) * w + x) * 16 + c;
  out[i] = Bf16((float(unpacked[src_idx]) - mean[c]) / stddev[c]);
}

__global__ void CopyColumns(const B* x, B* y, int rows, int in_cols, int start,
                            int out_cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * out_cols)
    y[i] = x[(i / out_cols) * in_cols + start + i % out_cols];
}

__global__ void Embedding(const B* w, B* y, const std::uint32_t* ids, int rows,
                          int cols) {
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < static_cast<std::size_t>(rows) * cols)
    y[i] = w[static_cast<std::size_t>(ids[i / cols]) * cols + i % cols];
}

__global__ void Im2col(const B* x, B* y, int height, int width, int channels,
                       int kernel, int stride, int padding, int upscale,
                       int out_width, int start, int count) {
  const int k = channels * kernel * kernel;
  const auto i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(count) * k)
    return;
  const int pixel = start + i / k;
  const int kc = i % k;
  const int c = kc / (kernel * kernel);
  const int sy =
      (pixel / out_width) * stride - padding + (kc / kernel) % kernel;
  const int sx = (pixel % out_width) * stride - padding + kc % kernel;
  y[i] =
      (sy >= 0 && sx >= 0 && sy < height * upscale && sx < width * upscale)
          ? x[(static_cast<std::size_t>(sy / upscale) * width + sx / upscale) *
                  channels +
              c]
          : Bf16(0.0F);
}

__global__ void Dora(float* w, const float* delta, const float* magnitude,
                     int cols, float strength) {
  __shared__ float scratch[256];
  const auto offset = static_cast<std::size_t>(blockIdx.x) * cols;
  float square = 0;
  for (int c = threadIdx.x; c < cols; c += blockDim.x)
    square += w[offset + c] * w[offset + c];
  const float scale =
      magnitude[blockIdx.x] / (sqrtf(Sum(square, scratch)) + FLT_EPSILON);
  for (int c = threadIdx.x; c < cols; c += blockDim.x) {
    const float value = w[offset + c];
    const float calc = (value + delta[offset + c]) * scale;
    w[offset + c] = strength == 1 ? calc : value + strength * (calc - value);
  }
}

void BlasCheck(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS)
    throw std::runtime_error("Krea 2 hipBLAS failed: " +
                             std::to_string(status));
}

unsigned Blocks(std::size_t n) {
  return static_cast<unsigned>((n + 255) / 256);
}
B* Ptr(const Matrix& m) { return reinterpret_cast<B*>(m.data); }

}  // namespace

void ReorderHeads(const std::uint16_t* input, std::uint16_t* output, int rows,
                  int heads, int kv_heads, int dim, bool inverse,
                  hipStream_t stream) {
  const auto* x = reinterpret_cast<const B*>(input);
  auto* y = reinterpret_cast<B*>(output);
  if (dim == 128 && rows >= 128) {
    const dim3 grid((heads + 7) / 8, (rows + 7) / 8);
    if (inverse)
      HeadLayout128<true>
          <<<grid, 256, 0, stream>>>(x, y, rows, heads, kv_heads);
    else
      HeadLayout128<false>
          <<<grid, 256, 0, stream>>>(x, y, rows, heads, kv_heads);
  } else {
    HeadLayout<<<Blocks(static_cast<std::size_t>(rows) * heads * dim), 256, 0,
                 stream>>>(x, y, rows, heads, kv_heads, dim, inverse);
  }
}

void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale) {
  hipblasAtomicsMode_t atomics{};
  BlasCheck(hipblasGetAtomicsMode(blas, &atomics));
  BlasCheck(hipblasSetAtomicsMode(blas, HIPBLAS_ATOMICS_NOT_ALLOWED));
  const float one = 1;
  const auto status =
      hipblasSgemm(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, cols, rows, rank, &scale,
                   down, cols, up, rank, &one, weight, cols);
  BlasCheck(hipblasSetAtomicsMode(blas, atomics));
  BlasCheck(status);
}

void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream) {
  Dora<<<rows, 256, 0, stream>>>(weight, delta, magnitude, cols, strength);
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(std::string("Krea 2 HIP: ") +
                             hipGetErrorString(status));
}

Matrix Matrix::Slice(int start, int count) const {
  if (packed || int8 || start < 0 || count < 0 || start > rows - count)
    throw std::logic_error("invalid Krea 2 tensor slice");
  Matrix out;
  out.owner = owner;
  out.data = data + static_cast<std::size_t>(start) * cols;
  out.rows = count;
  out.cols = cols;
  return out;
}

Matrix Matrix::Reshape(int r, int c) const {
  if (packed || int8 || r <= 0 || c <= 0 ||
      static_cast<std::size_t>(r) * c != size())
    throw std::logic_error("invalid Krea 2 tensor reshape");
  Matrix out;
  out.owner = owner;
  out.data = data;
  out.rows = r;
  out.cols = c;
  return out;
}

struct Runtime::Pool {
  std::size_t max_cached_bytes = 8ULL << 30;
  std::multimap<std::size_t, void*> free;
  std::size_t cached_bytes{0};
  ~Pool() { Clear(); }
  void Clear() noexcept {
    for (auto [size, p] : free) {
      (void)size;
      (void)hipFree(p);
    }
    free.clear();
    cached_bytes = 0;
  }
  void Release(void* p, std::size_t bytes) noexcept {
    if (cached_bytes <= max_cached_bytes &&
        bytes <= max_cached_bytes - cached_bytes) {
      try {
        free.emplace(bytes, p);
        cached_bytes += bytes;
        return;
      } catch (...) {
      }
    }
    (void)hipFree(p);
  }
  std::shared_ptr<void> Allocate(std::size_t bytes,
                                 const std::shared_ptr<Pool>& self) {
    void* p = nullptr;
    auto it = free.lower_bound(bytes);
    if (it != free.end() && it->first <= bytes * 2) {
      bytes = it->first;
      p = it->second;
      cached_bytes -= bytes;
      free.erase(it);
    } else {
      auto status = hipMalloc(&p, bytes);
      if (status == hipErrorOutOfMemory && !free.empty()) {
        Clear();
        (void)hipGetLastError();
        status = hipMalloc(&p, bytes);
      }
      Check(status);
    }
    return std::shared_ptr<void>(p, [self, bytes](void* value) noexcept {
      self->Release(value, bytes);
    });
  }
};

Runtime::Runtime(const Weights& weights, QuantMode quant)
    : pool_(std::make_shared<Pool>()), weights_(weights), quant_(quant) {
  if (quant == QuantMode::kInt8)
    for (const auto& [name, weight] : weights_.Group("transformer."))
      if (weight->int8_scales)
        throw std::invalid_argument(
            "Krea 2 checkpoint is already INT8; omit --krea2-quant int8");
  Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
  try {
    BlasCheck(hipblasCreate(&blas_));
    BlasCheck(hipblasSetStream(blas_, stream_));
  } catch (...) {
    if (blas_)
      (void)hipblasDestroy(blas_);
    (void)hipStreamDestroy(stream_);
    throw;
  }
}

Runtime::~Runtime() {
  (void)hipStreamSynchronize(stream_);
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (staging_[i])
      (void)hipHostFree(staging_[i]);
    if (staging_done_[i])
      (void)hipEventDestroy(staging_done_[i]);
  }
  device_weights_.clear();
  float_weights_.clear();
  packed_source_ = {};
  packed_input_ = {};
  int8_source_ = {};
  int8_input_ = {};
  pool_.reset();
  if (blas_)
    (void)hipblasDestroy(blas_);
  if (stream_)
    (void)hipStreamDestroy(stream_);
}

void Runtime::UploadMapped(void* device, const void* host, std::size_t bytes) {
  constexpr std::size_t kStagingBytes = 64ULL << 20;
  for (std::size_t i = 0; i < staging_.size(); ++i) {
    if (!staging_[i])
      Check(hipHostMalloc(&staging_[i], kStagingBytes, hipHostMallocDefault));
    if (!staging_done_[i])
      Check(hipEventCreateWithFlags(&staging_done_[i], hipEventDisableTiming));
  }
  auto* target = static_cast<std::byte*>(device);
  const auto* source = static_cast<const std::byte*>(host);
  for (std::size_t offset = 0, slot = 0; offset < bytes;
       offset += kStagingBytes, slot ^= 1U) {
    const auto chunk = std::min(kStagingBytes, bytes - offset);
    Check(hipEventSynchronize(staging_done_[slot]));
    std::memcpy(staging_[slot], source + offset, chunk);
    Check(hipMemcpyAsync(target + offset, staging_[slot], chunk,
                         hipMemcpyHostToDevice, stream_));
    Check(hipEventRecord(staging_done_[slot], stream_));
  }
}

Matrix Runtime::Raw(std::size_t bytes) {
  if (!bytes || bytes > (32ULL << 30))
    throw std::length_error("Krea 2 tensor exceeds memory limit");
  auto owner = pool_->Allocate(bytes, pool_);
  Matrix out;
  out.owner = owner;
  out.data = static_cast<std::uint16_t*>(owner.get());
  out.rows = 1;
  out.cols = 1;
  return out;
}

Matrix Runtime::New(int rows, int cols) {
  if (rows <= 0 || cols <= 0)
    throw std::logic_error("empty Krea 2 tensor");
  auto m = Raw(static_cast<std::size_t>(rows) * cols * 2);
  m.rows = rows;
  m.cols = cols;
  return m;
}

Matrix Runtime::Upload(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("Krea 2 upload size mismatch");
  Matrix result = New(rows, cols);
  std::vector<std::uint16_t> packed(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto bits = std::bit_cast<std::uint32_t>(values[i]);
    packed[i] = static_cast<std::uint16_t>(
        (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
  }
  Check(hipMemcpyAsync(result.data, packed.data(), packed.size() * 2,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  return result;
}

Matrix Runtime::UploadFloat(std::span<const float> values, int rows, int cols) {
  if (values.size() != static_cast<std::size_t>(rows) * cols)
    throw std::logic_error("FP32 upload size mismatch");
  auto out = New(rows, cols * 2);
  Check(hipMemcpyAsync(out.data, values.data(), values.size() * 4,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  return out;
}

Matrix Runtime::WeightFloat(std::string_view name) {
  if (auto it = float_weights_.find(name); it != float_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  if (w.int8_scales || w.fp8_scale)
    throw std::logic_error("cannot read quantized weight as float: " +
                           std::string(name));
  const int rows = w.shape.empty() ? 1 : w.shape[0];
  std::size_t elems = 1;
  for (int d : w.shape)
    elems *= static_cast<std::size_t>(d);
  const int cols = static_cast<int>(elems / rows);
  Matrix out = New(rows, cols * 2);
  if (!w.bf16 && !w.fp16) {
    UploadMapped(out.data, w.data, elems * 4);
  } else {
    auto tmp = Raw(elems * 2);
    UploadMapped(tmp.data, w.data, elems * 2);
    auto* dst = reinterpret_cast<float*>(out.data);
    if (w.fp16)
      WeightToFloat<<<Blocks(elems), 256, 0, stream_>>>(
          reinterpret_cast<const __half*>(tmp.data), dst, elems);
    else
      WeightToFloat<<<Blocks(elems), 256, 0, stream_>>>(Ptr(tmp), dst, elems);
    Synchronize();
  }
  weight_bytes_ += elems * 4;
  float_weights_.emplace(std::string(name), out);
  return out;
}

Matrix Runtime::Weight(std::string_view name) {
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const std::string te_prefix = weights_.TextEncoderPrefix();
  const std::array<std::string_view, 4> groups = {
      "transformer.", te_prefix, "vae.decoder.", "vae.encoder."};
  for (const std::string_view prefix : groups) {
    if (name.starts_with(prefix) &&
        std::ranges::find(prefetched_groups_, prefix) ==
            prefetched_groups_.end()) {
      if (!UploadGroup(prefix))
        weights_.Prefetch(prefix);
      prefetched_groups_.emplace_back(prefix);
      break;
    }
  }
  if (auto it = device_weights_.find(name); it != device_weights_.end())
    return it->second;
  const auto& w = weights_.Get(name);
  auto target = Stage(w);
  UploadMapped(target.raw.data ? target.raw.data : target.m.data, w.data,
               w.bytes);
  return Store(name, w, std::move(target));
}

Runtime::StagedWeight Runtime::Stage(const krea2::Weight& w) {
  const int rows = w.shape.empty() ? 1 : w.shape[0];
  std::size_t count = 1;
  for (int d : w.shape)
    count *= static_cast<std::size_t>(d);
  if (count / rows > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::runtime_error("Krea 2 weight exceeds matrix dimensions");
  if (w.int8_scales) {
    auto packed = Raw(count);
    auto scales = Raw(static_cast<std::size_t>(rows) * sizeof(float));
    packed.rows = rows;
    packed.cols = static_cast<int>(count / rows);
    packed.packed = packed.int8 = true;
    packed.int8_input = w.convrot ? Int8Input::kConvRot : Int8Input::kComfy;
    packed.scale_owner = std::move(scales.owner);
    packed.scales = reinterpret_cast<float*>(scales.data);
    return {std::move(packed), Raw(count)};
  }
  StagedWeight target{.m = New(rows, static_cast<int>(count / rows)), .raw = {}};
  if (!w.bf16 || w.temporal_kernel > 1)
    target.raw = Raw(w.bytes);
  return target;
}

bool Runtime::UploadGroup(std::string_view prefix) {
  constexpr std::size_t kBatchBytes = 256ULL << 20;
  std::vector<
      std::tuple<std::string_view, const krea2::Weight*, StagedWeight>>
      staged;
  std::string error;
  auto uploader = gufo::hip::WeightUpload::Create(weights_.Files(), &error);
  if (!uploader)
    return false;
  Synchronize();
  std::size_t staged_bytes = 0;
  const auto flush = [&] {
    if (!uploader->Finish(&error))
      throw std::runtime_error("Krea 2 weight upload failed: " + error);
    for (auto& [name, w, target] : staged)
      Store(name, *w, std::move(target));
    staged.clear();
    staged_bytes = 0;
  };
  for (const auto& [name, w] : weights_.Group(prefix)) {
    if (device_weights_.contains(name))
      continue;
    const auto bytes = w->int8_scales
                           ? w->bytes * 2 + w->shape[0] * sizeof(float)
                           : w->fp8_scale ? w->bytes * 3
                           : w->fp16 ? w->bytes * 2
                           : (w->bf16 ? w->bytes : w->bytes + w->bytes / 2);
    if (!staged.empty() &&
        bytes > kBatchBytes - std::min(staged_bytes, kBatchBytes))
      flush();
    auto target = Stage(*w);
    void* destination = target.raw.data ? target.raw.data : target.m.data;
    staged.emplace_back(name, w, std::move(target));
    staged_bytes += bytes;
    if (!uploader->Copy(w->file, w->offset, w->bytes, destination, &error))
      throw std::runtime_error("Krea 2 weight upload failed for " +
                               std::string(name) + ": " + error);
  }
  flush();
  return true;
}

Matrix Runtime::Store(std::string_view name, const krea2::Weight& w,
                      StagedWeight target) {
  Matrix m = std::move(target.m);
  const int rows = m.rows, cols = m.cols;
  const auto count = static_cast<std::size_t>(rows) * cols;
  if (m.int8) {
    PackInt8(reinterpret_cast<const std::int8_t*>(target.raw.data),
             reinterpret_cast<std::int8_t*>(m.data), rows, cols, stream_);
    Check(hipGetLastError());
    if (w.scalar_int8_scale) {
      float scale;
      std::memcpy(&scale, w.int8_scales, sizeof(scale));
      FillWeightScale<<<Blocks(rows), 256, 0, stream_>>>(m.scales, scale, rows);
      Check(hipGetLastError());
    } else {
      UploadMapped(m.scales, w.int8_scales,
                   static_cast<std::size_t>(rows) * sizeof(float));
    }
    Synchronize();
    weight_bytes_ += m.byte_size();
    device_weights_.emplace(std::string(name), m);
    return m;
  }
  if (target.raw.data) {
    if (w.temporal_kernel > 1) {
      const int hw = w.shape[2] * w.shape[3];
      if (w.bf16)
        ExtractTemporalSlice<<<Blocks(count), 256, 0, stream_>>>(
            Ptr(target.raw), Ptr(m), w.temporal_kernel, w.temporal_slice, hw, count);
      else if (w.fp16)
        ExtractTemporalSlice<<<Blocks(count), 256, 0, stream_>>>(
            reinterpret_cast<const __half*>(target.raw.data), Ptr(m),
            w.temporal_kernel, w.temporal_slice, hw, count);
      else
        ExtractTemporalSlice<<<Blocks(count), 256, 0, stream_>>>(
            reinterpret_cast<const float*>(target.raw.data), Ptr(m),
            w.temporal_kernel, w.temporal_slice, hw, count);
    } else if (w.fp16) {
      FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
          reinterpret_cast<const __half*>(target.raw.data), Ptr(m), count);
    } else if (w.fp8_scale) {
      float scale;
      std::memcpy(&scale, w.fp8_scale, sizeof(scale));
      ScaledE4M3ToBf16<<<Blocks(count), 256, 0, stream_>>>(
          reinterpret_cast<const std::uint8_t*>(target.raw.data), Ptr(m), count,
          scale);
    } else if (!w.bf16) {
      FloatToBf16<<<Blocks(count), 256, 0, stream_>>>(
          reinterpret_cast<const float*>(target.raw.data), Ptr(m), count);
    }
    target.raw = {};
  }
  if (const auto lora = loras_.find(name); lora != loras_.end())
    MergeLoras(m, lora->second);
  const bool is_embedding = name.ends_with("embed_tokens.weight");
  const bool packed_convolution = w.shape.size() == 4 && w.shape[2] == 3 &&
                                  w.shape[3] == 3 &&
                                  Convolve3Shape(w.shape[1], rows);
  const bool is_dense_no_bias =
      !is_embedding && w.shape.size() == 2 && DenseShape(rows, cols) &&
      name.ends_with(".weight") &&
      !weights_.Contains(std::string(name.substr(0, name.size() - 7)) +
                         ".bias");
  const bool quantize_int8 =
      quant_ == QuantMode::kInt8 && is_dense_no_bias &&
      name.starts_with("transformer.transformer_blocks.") && rows >= 256;

  if (quantize_int8) {
    auto qbuf = Raw(count);
    auto sbuf = Raw(static_cast<std::size_t>(rows) * sizeof(float));
    Matrix q;
    q.owner = qbuf.owner;
    q.data = qbuf.data;
    q.scale_owner = sbuf.owner;
    q.scales = reinterpret_cast<float*>(sbuf.data);
    q.rows = rows;
    q.cols = cols;
    q.packed = true;
    q.int8 = true;
    QuantizePackInt8(m.data, reinterpret_cast<std::int8_t*>(q.data), q.scales,
                     rows, cols, stream_);
    m = std::move(q);
  } else if (packed_convolution || is_dense_no_bias) {
    auto packed = New(rows, cols);
    PackDense16(m.data, packed.data, rows, cols, stream_);
    packed.packed = true;
    m = std::move(packed);
  }
  Synchronize();
  weight_bytes_ += m.byte_size();
  device_weights_.emplace(std::string(name), m);
  return m;
}

void Runtime::MergeLoras(Matrix& weight, std::span<const LoraTerm> terms) {
  const auto upload = [&](const LoraTensor& tensor, std::size_t first,
                          std::size_t count) {
    const auto values = LoraFloats(tensor, first, count);
    auto device = Raw(count * 4);
    UploadMapped(device.data, values.data(), count * 4);
    return device;
  };
  const auto n = weight.size();
  auto scratch = Raw(n * 4);
  auto* w = reinterpret_cast<float*>(scratch.data);
  WeightToFloat<<<Blocks(n), 256, 0, stream_>>>(Ptr(weight), w, n);
  for (const auto& term : terms) {
    const auto& patch = *term.patch;
    if (patch.base_row < 0 || patch.base_row + patch.rows > weight.rows ||
        patch.cols != weight.cols)
      throw std::logic_error("LoRA patch shape mismatch: " + patch.target);
    const auto first = static_cast<std::size_t>(patch.first_row);
    const auto count = static_cast<std::size_t>(patch.rows) * patch.cols;
    auto* rows = w + static_cast<std::size_t>(patch.base_row) * patch.cols;
    if (patch.diff.data) {
      const auto diff = upload(patch.diff, first * patch.cols, count);
      BlasCheck(hipblasSaxpy(blas_, static_cast<int>(count), &term.strength,
                             reinterpret_cast<const float*>(diff.data), 1, rows,
                             1));
      continue;
    }
    const auto up = upload(patch.up, first * patch.rank,
                           static_cast<std::size_t>(patch.rows) * patch.rank);
    const auto down = upload(
        patch.down, 0, static_cast<std::size_t>(patch.rank) * patch.cols);
    const auto* u = reinterpret_cast<const float*>(up.data);
    const auto* d = reinterpret_cast<const float*>(down.data);
    if (!patch.magnitude.data) {
      LoraLowRank(blas_, rows, u, d, patch.rows, patch.cols, patch.rank,
                  patch.scale * term.strength);
      continue;
    }
    auto delta = Raw(count * 4);
    auto* dw = reinterpret_cast<float*>(delta.data);
    Check(hipMemsetAsync(dw, 0, count * 4, stream_));
    LoraLowRank(blas_, dw, u, d, patch.rows, patch.cols, patch.rank,
                patch.scale);
    const auto magnitude = upload(patch.magnitude, first, patch.rows);
    LoraDora(rows, dw, reinterpret_cast<const float*>(magnitude.data),
             patch.rows, patch.cols, term.strength, stream_);
  }
  FloatToBf16<<<Blocks(n), 256, 0, stream_>>>(w, Ptr(weight), n);
  Check(hipGetLastError());
}

std::vector<std::string> Runtime::SetLoras(
    std::map<std::string, std::vector<LoraTerm>, std::less<>> terms) {
  std::map<std::string, std::vector<ResidualLora>, std::less<>> residuals;
  for (auto it = terms.begin(); it != terms.end();) {
    const auto& [name, layers] = *it;
    const auto& base = weights_.Get(name);
    if (!base.int8_scales) {
      ++it;
      continue;
    }
    auto& ready = residuals[name];
    for (const auto& term : layers) {
      const auto& p = *term.patch;
      if (p.magnitude.data || p.diff.data)
        throw std::invalid_argument(
            "native INT8 requires low-rank LoRA (no DoRA or dense diff): " + name);
      if (p.base_row < 0 || p.base_row + p.rows > base.shape[0] ||
          p.cols != base.shape[1])
        throw std::logic_error("LoRA patch shape mismatch: " + name);
      auto down = Upload(LoraFloats(p.down, 0, std::size_t(p.rank) * p.cols),
                         p.rank, p.cols);
      auto up = Upload(LoraFloats(p.up, std::size_t(p.first_row) * p.rank,
                                 std::size_t(p.rows) * p.rank), p.rows, p.rank);
      ready.push_back({std::move(down), std::move(up), p.base_row,
                       term.strength * p.scale});
    }
    it = terms.erase(it);
  }
  std::vector<std::string> rebuild;
  const auto drop = [&](const std::string& name) {
    const auto it = device_weights_.find(name);
    if (it == device_weights_.end())
      return false;
    weight_bytes_ -= it->second.byte_size();
    device_weights_.erase(it);
    return true;
  };
  for (const auto& entry : loras_)
    if (!terms.contains(entry.first) && drop(entry.first))
      rebuild.push_back(entry.first);
  for (const auto& [name, next] : terms) {
    const auto old = loras_.find(name);
    if (old != loras_.end() && device_weights_.contains(name) &&
        std::equal(old->second.begin(), old->second.end(), next.begin(),
                   next.end(), [](const LoraTerm& a, const LoraTerm& b) {
                     return a.patch == b.patch && a.strength == b.strength;
                   }))
      continue;
    drop(name);
    rebuild.push_back(name);
  }
  loras_ = std::move(terms);
  residual_loras_ = std::move(residuals);
  return rebuild;
}

void Runtime::ApplyResidualLoras(const Matrix& input, Matrix& output,
                                 std::string_view weight_name) {
  const auto found = residual_loras_.find(weight_name);
  if (found == residual_loras_.end())
    return;
  for (const auto& term : found->second) {
    auto middle = New(input.rows, term.down.rows);
    Matmul(input, term.down, middle);
    auto delta = New(input.rows, term.up.rows);
    Matmul(middle, term.up, delta);
    AddLoraResidual<<<Blocks(delta.size()), 256, 0, stream_>>>(
        Ptr(output), Ptr(delta), term.scale, output.cols, term.up.rows,
        term.base_row, delta.size());
    Check(hipGetLastError());
  }
}

void Runtime::Evict(std::string_view prefix) {
  Synchronize();
  for (auto it = device_weights_.begin(); it != device_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.byte_size();
      it = device_weights_.erase(it);
    } else {
      ++it;
    }
  }
  for (auto it = float_weights_.begin(); it != float_weights_.end();) {
    if (it->first.starts_with(prefix)) {
      weight_bytes_ -= it->second.size() * 2;
      it = float_weights_.erase(it);
    } else {
      ++it;
    }
  }
  std::erase(prefetched_groups_, std::string(prefix));
  Trim();
}

std::size_t Runtime::CachedBytes() const { return pool_->cached_bytes; }

std::size_t Runtime::MissingBytes(std::string_view prefix) const {
  std::size_t bytes = 0;
  for (const auto& [name, w] : weights_.Group(prefix))
    if (!device_weights_.contains(name))
      bytes += w->int8_scales
                   ? w->bytes + w->shape[0] * sizeof(float)
                   : w->fp8_scale ? w->bytes * 2
                   : w->bytes / (w->temporal_kernel * ((w->bf16 || w->fp16) ? 1 : 2));
  return bytes;
}

void Runtime::SetCacheLimit(std::size_t bytes) {
  pool_->max_cached_bytes = bytes;
}

void Runtime::Trim() {
  Synchronize();
  packed_source_ = {};
  packed_input_ = {};
  int8_source_ = {};
  int8_input_ = {};
  pool_->Clear();
}

Matrix Runtime::PackedInput(const Matrix& x) {
  if (x.packed)
    return x;
  if (packed_source_.data != x.data || packed_source_.rows != x.rows ||
      packed_source_.cols != x.cols) {
    auto packed = New(x.rows, x.cols);
    PackDense16(x.data, packed.data, x.rows, x.cols, stream_);
    packed.packed = true;
    packed_source_ = x;
    packed_input_ = std::move(packed);
  }
  return packed_input_;
}

Matrix Runtime::PackedInt8Input(const Matrix& x, Int8Input format) {
  if (x.packed)
    throw std::logic_error("Krea 2 INT8 projection requires row-major BF16 input");
  if (int8_source_.data != x.data || int8_source_.rows != x.rows ||
      int8_source_.cols != x.cols || int8_input_.int8_input != format) {
    auto qbuf = Raw(x.size());
    auto sbuf = Raw(static_cast<std::size_t>(x.rows) * sizeof(float));
    Matrix q;
    q.owner = qbuf.owner;
    q.data = qbuf.data;
    q.scale_owner = sbuf.owner;
    q.scales = reinterpret_cast<float*>(sbuf.data);
    q.rows = x.rows;
    q.cols = x.cols;
    q.packed = true;
    q.int8 = true;
    q.int8_input = format;
    auto* output = reinterpret_cast<std::int8_t*>(q.data);
    if (format == Int8Input::kLegacy) {
      QuantizePackInt8(x.data, output, q.scales, x.rows, x.cols, stream_);
    } else {
      Matrix rotated;
      if (format == Int8Input::kConvRot) {
        rotated = New(x.rows, x.cols);
        RotateConvRot256(x.data, rotated.data, x.rows, x.cols, stream_);
      }
      QuantizePackComfyInt8(rotated.data ? rotated.data : x.data, output,
                            q.scales, x.rows, x.cols, stream_);
    }
    int8_source_ = x;
    int8_input_ = std::move(q);
  }
  return int8_input_;
}

void Runtime::Matmul(const Matrix& x, const Matrix& w, Matrix& output,
                     const Matrix* bias, bool convolution) {
  if (x.cols != w.cols || output.cols != w.rows || output.rows != x.rows)
    throw std::logic_error("Krea 2 GEMM shape mismatch");
  if (bias && bias->size() != static_cast<std::size_t>(output.cols))
    throw std::logic_error("Krea 2 bias shape mismatch");
  if (w.int8) {
    if (bias)
      throw std::logic_error("Krea 2 INT8 projection does not support bias");
    const auto qx = PackedInt8Input(x, w.int8_input);
    if (!DenseInt8(reinterpret_cast<const std::int8_t*>(w.data), w.scales,
                   reinterpret_cast<const std::int8_t*>(qx.data), qx.scales,
                   output.data, x.rows, w.rows, x.cols, stream_))
      throw std::logic_error("unsupported Krea 2 INT8 projection");
    Check(hipGetLastError());
    return;
  }
  if (w.packed) {
    if (bias)
      throw std::logic_error("Krea 2 packed projection contract mismatch");
    const auto packed = PackedInput(x);
    if (!DenseBf16(w.data, packed.data, output.data, x.rows, w.rows, x.cols,
                   stream_))
      throw std::logic_error("unsupported Krea 2 packed projection");
    Check(hipGetLastError());
    return;
  }
  if (x.packed)
    throw std::logic_error("Krea 2 packed input requires a packed projection");
  const float alpha = 1, beta = 0;
  Matrix accumulation;
  void* dst = output.data;
  if (bias) {
    accumulation = Raw(output.size() * 4);
    dst = accumulation.data;
  }
  if (!gemm_.Run(w.data, x.data, dst, x.rows, w.rows, x.cols, bias != nullptr,
                 stream_))
    BlasCheck(hipblasGemmEx(blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, w.rows, x.rows,
                            x.cols, &alpha, w.data, HIP_R_16BF, w.cols, x.data,
                            HIP_R_16BF, x.cols, &beta, dst,
                            bias ? HIP_R_32F : HIP_R_16BF, output.cols,
                            HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  if (bias) {
    if (convolution)
      Bias<true><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
    else
      Bias<false><<<Blocks(output.size()), 256, 0, stream_>>>(
          reinterpret_cast<float*>(accumulation.data), Ptr(*bias), Ptr(output),
          output.cols, output.size());
  }
  Check(hipGetLastError());
}

Matrix Runtime::Linear(const Matrix& x, const std::string& name) {
  const auto weight_name = name + ".weight";
  const auto w = Weight(weight_name);
  auto out = New(x.rows, w.rows);
  Matrix bias;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  Matmul(x, w, out, bias.data ? &bias : nullptr,
         weights_.Get(weight_name).shape.size() > 2);
  if (w.int8_input != Int8Input::kLegacy)
    ApplyResidualLoras(x, out, weight_name);
  return out;
}

Matrix Runtime::GatedLinear(const Matrix& x, const std::string& gate,
                            const std::string& up) {
  const auto gate_weight = gate + ".weight", up_weight = up + ".weight";
  const auto g = Weight(gate_weight), u = Weight(up_weight);
  if (!g.packed || !u.packed || g.int8 != u.int8 ||
      g.int8_input != u.int8_input ||
      g.rows != u.rows ||
      g.cols != u.cols || x.cols != g.cols)
    throw std::logic_error("Krea 2 gated projection contract mismatch");
  auto out = New(x.rows, g.rows);
  if (g.int8) {
    if (g.int8_input != Int8Input::kLegacy &&
        (residual_loras_.contains(gate_weight) || residual_loras_.contains(up_weight))) {
      auto gates = New(x.rows, g.rows), ups = New(x.rows, u.rows);
      Matmul(x, g, gates);
      Matmul(x, u, ups);
      ApplyResidualLoras(x, gates, gate_weight);
      ApplyResidualLoras(x, ups, up_weight);
      SwiGluRowMajor<<<Blocks(out.size()), 256, 0, stream_>>>(
          Ptr(gates), Ptr(ups), Ptr(out), out.size());
      Check(hipGetLastError());
      return out;
    }
    const auto qx = PackedInt8Input(x, g.int8_input);
    if (!DenseSwiGluInt8(reinterpret_cast<const std::int8_t*>(g.data), g.scales,
                         reinterpret_cast<const std::int8_t*>(u.data), u.scales,
                         reinterpret_cast<const std::int8_t*>(qx.data),
                         qx.scales, out.data, x.rows, g.rows, x.cols, stream_))
      throw std::logic_error("unsupported Krea 2 INT8 gated projection");
    Check(hipGetLastError());
    return out;
  }
  const auto packed = PackedInput(x);
  if (!DenseSwiGlu(g.data, u.data, packed.data, out.data, x.rows, g.rows,
                   x.cols, stream_))
    throw std::logic_error("unsupported Krea 2 gated projection");
  Check(hipGetLastError());
  out.packed = true;
  return out;
}

Matrix Runtime::Normalize(const Matrix& x, Norm kind, const std::string& weight,
                          float epsilon, bool silu) {
  Matrix w, bias;
  if (!weight.empty()) {
    w = Weight(weight + (kind == Norm::kVae ? ".gamma" : ".weight"));
    if (weights_.Contains(weight + ".bias"))
      bias = Weight(weight + ".bias");
    if (w.size() != static_cast<std::size_t>(x.cols))
      throw std::logic_error("Krea 2 norm shape mismatch");
  }
  auto out = New(x.rows, x.cols);
  if (x.cols <= 1152) {
    if (silu)
      WaveNorm<true><<<(x.rows + 7) / 8, 256, 0, stream_>>>(
          Ptr(x), Ptr(out), Ptr(w), Ptr(bias), x.rows, x.cols,
          static_cast<int>(kind), epsilon);
    else
      WaveNorm<false><<<(x.rows + 7) / 8, 256, 0, stream_>>>(
          Ptr(x), Ptr(out), Ptr(w), Ptr(bias), x.rows, x.cols,
          static_cast<int>(kind), epsilon);
  } else {
    if (silu)
      NormKernel<true><<<x.rows, 256, 0, stream_>>>(
          Ptr(x), Ptr(out), Ptr(w), Ptr(bias), x.cols, static_cast<int>(kind),
          epsilon);
    else
      NormKernel<false><<<x.rows, 256, 0, stream_>>>(
          Ptr(x), Ptr(out), Ptr(w), Ptr(bias), x.cols, static_cast<int>(kind),
          epsilon);
  }
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ZeroRmsNorm(const Matrix& x, const std::string& weight_name,
                            float epsilon) {
  const auto w = WeightFloat(weight_name + ".weight");
  if (w.size() != static_cast<std::size_t>(x.cols) * 2)
    throw std::logic_error("Krea 2 ZeroRmsNorm weight shape mismatch");
  auto out = New(x.rows, x.cols);
  if (x.cols == 128) {
    ZeroRmsFloatWeightWave128<<<(x.rows + 7) / 8, 256, 0, stream_>>>(
        Ptr(x), Ptr(out), reinterpret_cast<const float*>(w.data), x.rows,
        epsilon);
  } else {
    ZeroRmsFloatWeightKernel<<<x.rows, 256, 0, stream_>>>(
        Ptr(x), Ptr(out), reinterpret_cast<const float*>(w.data), x.cols,
        epsilon);
  }
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::BlockModulation(const Matrix& temb_mod,
                                const std::string& table_name) {
  const auto table = WeightFloat(table_name);
  const int n = static_cast<int>(temb_mod.size());
  if (table.size() != static_cast<std::size_t>(n) * 2)
    throw std::logic_error("Krea 2 BlockModulation shape mismatch");
  auto out = New(6, (n / 6) * 2);
  BlockModKernel<<<Blocks(n), 256, 0, stream_>>>(
      Ptr(temb_mod), reinterpret_cast<const float*>(table.data),
      reinterpret_cast<float*>(out.data), n);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::FinalModulation(const Matrix& temb,
                                const std::string& table_name) {
  const auto table = WeightFloat(table_name);
  const int cols = temb.cols;
  if (temb.rows != 1 || table.size() != static_cast<std::size_t>(cols) * 4)
    throw std::logic_error("Krea 2 FinalModulation shape mismatch");
  auto out = New(2, cols * 2);
  FinalModKernel<<<Blocks(2 * cols), 256, 0, stream_>>>(
      Ptr(temb), reinterpret_cast<const float*>(table.data),
      reinterpret_cast<float*>(out.data), cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ZeroRmsModulate(const Matrix& x,
                                const std::string& norm_weight_name,
                                const Matrix& mod_fp32, int scale_slot,
                                int shift_slot, float epsilon) {
  if (x.cols != 6144)
    throw std::logic_error("ZeroRmsModulate expects cols=6144");
  const auto w = WeightFloat(norm_weight_name + ".weight");
  auto out = New(x.rows, x.cols);
  const auto* mod = reinterpret_cast<const float*>(mod_fp32.data);
  ZeroRmsModulate6144<<<x.rows, 256, 0, stream_>>>(
      Ptr(x), Ptr(out), reinterpret_cast<const float*>(w.data),
      mod + static_cast<std::size_t>(scale_slot) * 6144,
      mod + static_cast<std::size_t>(shift_slot) * 6144, epsilon);
  Check(hipGetLastError());
  return out;
}

std::pair<Matrix, Matrix> Runtime::GateResidualZeroRmsModulate(
    const Matrix& h, const Matrix& delta, const std::string& norm_weight_name,
    const Matrix& mod_fp32, int gate_slot, int scale_slot, int shift_slot,
    float epsilon) {
  if (h.cols != 6144 || h.rows != delta.rows || h.cols != delta.cols)
    throw std::logic_error("GateResidualZeroRmsModulate shape mismatch");
  const auto w = WeightFloat(norm_weight_name + ".weight");
  auto h_out = New(h.rows, h.cols);
  auto norm_out = New(h.rows, h.cols);
  const auto* mod = reinterpret_cast<const float*>(mod_fp32.data);
  GateResidualZeroRmsModulate6144<<<h.rows, 256, 0, stream_>>>(
      Ptr(h), Ptr(delta), Ptr(h_out), Ptr(norm_out),
      mod + static_cast<std::size_t>(gate_slot) * 6144,
      reinterpret_cast<const float*>(w.data),
      mod + static_cast<std::size_t>(scale_slot) * 6144,
      mod + static_cast<std::size_t>(shift_slot) * 6144, epsilon);
  Check(hipGetLastError());
  return {std::move(h_out), std::move(norm_out)};
}

Matrix Runtime::GateResidualAdd(const Matrix& h, const Matrix& delta,
                                const Matrix& mod_fp32, int gate_slot) {
  if (h.rows != delta.rows || h.cols != delta.cols)
    throw std::logic_error("GateResidualAdd shape mismatch");
  auto out = New(h.rows, h.cols);
  const auto* mod = reinterpret_cast<const float*>(mod_fp32.data);
  GateResidualKernel<<<Blocks(h.size()), 256, 0, stream_>>>(
      Ptr(h), Ptr(delta), mod + static_cast<std::size_t>(gate_slot) * h.cols,
      Ptr(out), h.rows, h.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ZeroRmsRotary128(const Matrix& x,
                                 const std::string& weight_name, int heads,
                                 const Matrix& frequencies, float epsilon,
                                 bool head_major) {
  const auto w = WeightFloat(weight_name + ".weight");
  if (x.packed || x.cols != heads * 128 || w.size() != 256 ||
      frequencies.rows != x.rows || frequencies.cols != 256)
    throw std::logic_error("Krea 2 ZeroRmsRotary128 shape mismatch");
  auto out = New(x.rows, x.cols);
  if (head_major)
    ZeroRmsRotary128Kernel<true><<<(x.rows * heads + 7) / 8, 256, 0, stream_>>>(
        Ptr(x), Ptr(out), reinterpret_cast<const float*>(w.data),
        reinterpret_cast<const float*>(frequencies.data), x.rows, heads,
        epsilon);
  else
    ZeroRmsRotary128Kernel<false>
        <<<(x.rows * heads + 7) / 8, 256, 0, stream_>>>(
            Ptr(x), Ptr(out), reinterpret_cast<const float*>(w.data),
            reinterpret_cast<const float*>(frequencies.data), x.rows, heads,
            epsilon);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Rope(const Matrix& x, int heads, int dim,
                     const Matrix& frequencies, int mode) {
  if (x.cols != heads * dim || frequencies.rows != x.rows ||
      frequencies.cols != dim * 2)
    throw std::logic_error("rotary shape mismatch");
  auto out = New(x.rows, x.cols);
  Rotary<<<Blocks(x.size() / 2), 256, 0, stream_>>>(
      Ptr(x), Ptr(out), reinterpret_cast<const float*>(frequencies.data),
      x.rows, heads, dim, mode);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Activate(const Matrix& x, Activation activation) {
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), nullptr, Ptr(out), x.size(), static_cast<int>(activation), 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SwiGlu(const Matrix& gate, const Matrix& up) {
  if (gate.rows != up.rows || gate.cols != up.cols)
    throw std::logic_error("SwiGLU shape mismatch");
  auto out = New(gate.rows, gate.cols);
  Elementwise<<<Blocks(gate.size()), 256, 0, stream_>>>(
      Ptr(gate), Ptr(up), Ptr(out), gate.size(), 4, 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::SigmoidMul(const Matrix& x, const Matrix& gate) {
  if (x.rows != gate.rows || x.cols != gate.cols)
    throw std::logic_error("SigmoidMul shape mismatch");
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(gate), Ptr(out), x.size(), 9, 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Add(const Matrix& a, const Matrix& b) {
  if (a.rows != b.rows || a.cols != b.cols)
    throw std::logic_error("residual shape mismatch");
  auto out = New(a.rows, a.cols);
  Elementwise<<<Blocks(a.size()), 256, 0, stream_>>>(Ptr(a), Ptr(b), Ptr(out),
                                                     a.size(), 5, 0);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Attention(const Matrix& q, const Matrix& k, const Matrix& v,
                          int heads, int kv_heads, int dim,
                          const std::vector<int>& key_limits,
                          const Matrix* gate, bool qk_head_major) {
  if (q.cols != heads * dim || k.cols != kv_heads * dim || v.cols != k.cols ||
      v.rows != k.rows || (heads % kv_heads) != 0 ||
      (!key_limits.empty() &&
       key_limits.size() != static_cast<std::size_t>(q.rows)) ||
      (gate && (gate->rows != q.rows || gate->cols != q.cols)))
    throw std::logic_error("Krea 2 attention shape mismatch");

  Matrix limits;
  if (!key_limits.empty()) {
    for (int n : key_limits)
      if (n < 1 || n > k.rows)
        throw std::logic_error("invalid attention key limit");
    limits = Raw(key_limits.size() * 4);
    Check(hipMemcpyAsync(limits.data, key_limits.data(), key_limits.size() * 4,
                         hipMemcpyHostToDevice, stream_));
    Synchronize();
  }

  // Native GQA FlashAttention (zero KV duplication + fused sigmoid gate).
  if (dim == 128 && k.rows >= 128 && q.rows >= 128) {
    Matrix qh = qk_head_major ? q : New(q.rows, heads * dim);
    Matrix kh = qk_head_major ? k : New(k.rows, kv_heads * dim);
    auto vh = New(v.rows, kv_heads * dim);
    auto out = New(q.rows, q.cols);
    if (!qk_head_major) {
      ReorderHeads(q.data, qh.data, q.rows, heads, heads, dim, false, stream_);
      ReorderHeads(k.data, kh.data, k.rows, kv_heads, kv_heads, dim, false,
                   stream_);
    }
    ReorderHeads(v.data, vh.data, v.rows, kv_heads, kv_heads, dim, false,
                 stream_);
    FusedAttention128(qh.data, kh.data, vh.data, gate ? gate->data : nullptr,
                      out.data, heads, kv_heads, q.rows, k.rows, 0, stream_,
                      q.rows, reinterpret_cast<const int*>(limits.data));
    Check(hipGetLastError());
    return out;
  }

  // General fallback for short sequences (text encoder / refiner) and VAE mid.
  auto qh = New(q.rows, heads * dim);
  auto kh = New(k.rows, heads * dim);
  auto vh = New(v.rows, heads * dim);
  auto out = New(q.rows, q.cols);
  ReorderHeads(q.data, qh.data, q.rows, heads, heads, dim, false, stream_);
  ReorderHeads(k.data, kh.data, k.rows, heads, kv_heads, dim, false, stream_);
  ReorderHeads(v.data, vh.data, v.rows, heads, kv_heads, dim, false, stream_);

  auto oh = New(q.rows, heads * dim);
  auto vf = Raw(vh.size() * 4), of = Raw(oh.size() * 4);
  WeightToFloat<<<Blocks(vh.size()), 256, 0, stream_>>>(
      Ptr(vh), reinterpret_cast<float*>(vf.data), vh.size());
  const int tile = std::min(128, q.rows);
  auto scores = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  auto probabilities = Raw(static_cast<std::size_t>(heads) * tile * k.rows * 4);
  const float alpha = 1, beta = 0;
  for (int start = 0; start < q.rows; start += tile) {
    const int count = std::min(tile, q.rows - start);
    if (!gemm_.RunBatched(kh.data,
                          qh.data + static_cast<std::size_t>(start) * dim,
                          scores.data, count, k.rows, dim, heads,
                          static_cast<std::int64_t>(k.rows) * dim,
                          static_cast<std::int64_t>(q.rows) * dim,
                          static_cast<std::int64_t>(k.rows) * count, stream_))
      BlasCheck(hipblasGemmStridedBatchedEx(
          blas_, HIPBLAS_OP_T, HIPBLAS_OP_N, k.rows, count, dim, &alpha,
          kh.data, HIP_R_16BF, dim, static_cast<hipblasStride>(k.rows) * dim,
          qh.data + static_cast<std::size_t>(start) * dim, HIP_R_16BF, dim,
          static_cast<hipblasStride>(q.rows) * dim, &beta, scores.data,
          HIP_R_32F, k.rows, static_cast<hipblasStride>(k.rows) * count, heads,
          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
    Softmax<<<heads * count, 256, 0, stream_>>>(
        reinterpret_cast<float*>(scores.data),
        reinterpret_cast<float*>(probabilities.data), k.rows, count, start,
        reinterpret_cast<int*>(limits.data), 1.0F / std::sqrt(float(dim)));
    BlasCheck(hipblasGemmStridedBatchedEx(
        blas_, HIPBLAS_OP_N, HIPBLAS_OP_N, dim, count, k.rows, &alpha, vf.data,
        HIP_R_32F, dim, static_cast<hipblasStride>(k.rows) * dim,
        probabilities.data, HIP_R_32F, k.rows,
        static_cast<hipblasStride>(k.rows) * count, &beta,
        reinterpret_cast<float*>(of.data) +
            static_cast<std::size_t>(start) * dim,
        HIP_R_32F, dim, static_cast<hipblasStride>(q.rows) * dim, heads,
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
  }
  FloatToBf16<<<Blocks(oh.size()), 256, 0, stream_>>>(
      reinterpret_cast<const float*>(of.data), Ptr(oh), oh.size());
  ReorderHeads(oh.data, out.data, q.rows, heads, heads, dim, true, stream_);
  if (gate)
    out = SigmoidMul(out, *gate);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::LayerwiseAttention(const Matrix& q, const Matrix& k,
                                   const Matrix& v, const Matrix& gate,
                                   int tokens, int layers, int heads) {
  if (layers > 16 || q.rows != tokens * layers || q.cols != heads * 128)
    throw std::logic_error("LayerwiseAttention shape mismatch");
  auto out = New(q.rows, q.cols);
  LayerwiseAttentionKernel<<<dim3(heads, tokens), 128, 0, stream_>>>(
      Ptr(q), Ptr(k), Ptr(v), Ptr(gate), Ptr(out), tokens, layers, heads);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::StackTextLayers(std::span<const Matrix> layers) {
  if (layers.empty())
    throw std::logic_error("empty text layers");
  const int tokens = layers[0].rows;
  const int dim = layers[0].cols;
  const int n_layers = static_cast<int>(layers.size());
  auto out = New(tokens * n_layers, dim);
  for (int l = 0; l < n_layers; ++l) {
    if (layers[l].rows != tokens || layers[l].cols != dim)
      throw std::logic_error("StackTextLayers shape mismatch");
    CopyTextLayerRow<<<Blocks(static_cast<std::size_t>(tokens) * dim), 256, 0,
                       stream_>>>(Ptr(layers[l]), Ptr(out), tokens, n_layers, l,
                                  dim);
  }
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ProjectTextLayers(const Matrix& x,
                                  const std::string& projector_name, int tokens,
                                  int layers) {
  const auto w = Weight(projector_name + ".weight");
  if (x.rows != tokens * layers || w.size() != static_cast<std::size_t>(layers))
    throw std::logic_error("ProjectTextLayers shape mismatch");
  auto out = New(tokens, x.cols);
  ProjectTextLayersKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(w), Ptr(out), tokens, layers, x.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Concat(std::span<const Matrix> matrices) {
  if (matrices.empty())
    throw std::logic_error("empty tensor concatenation");
  int rows = 0;
  for (const auto& m : matrices) {
    if (m.cols != matrices[0].cols)
      throw std::logic_error("concat shape mismatch");
    rows += m.rows;
  }
  auto out = New(rows, matrices[0].cols);
  std::size_t offset = 0;
  for (const auto& m : matrices) {
    Check(hipMemcpyAsync(out.data + offset, m.data, m.size() * 2,
                         hipMemcpyDeviceToDevice, stream_));
    offset += m.size();
  }
  return out;
}

Matrix Runtime::Columns(const Matrix& x, int start, int count) {
  if (start < 0 || count <= 0 || start > x.cols - count)
    throw std::logic_error("column slice");
  auto out = New(x.rows, count);
  CopyColumns<<<Blocks(out.size()), 256, 0, stream_>>>(Ptr(x), Ptr(out), x.rows,
                                                       x.cols, start, count);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Embed(const Matrix& weights,
                      std::span<const std::uint32_t> ids) {
  for (auto id : ids)
    if (id >= static_cast<unsigned>(weights.rows))
      throw std::logic_error("token ID range");
  auto indices = Raw(ids.size() * 4);
  Check(hipMemcpyAsync(indices.data, ids.data(), ids.size() * 4,
                       hipMemcpyHostToDevice, stream_));
  Synchronize();
  auto out = New(static_cast<int>(ids.size()), weights.cols);
  Embedding<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(weights), Ptr(out), reinterpret_cast<std::uint32_t*>(indices.data),
      out.rows, out.cols);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Conv(const Matrix& x, int height, int width,
                     const std::string& name, int stride, int padding,
                     int upscale) {
  const auto& spec = weights_.Get(name + ".weight");
  if (spec.shape.size() != 4 || spec.shape[1] != x.cols ||
      spec.shape[2] != spec.shape[3] || x.rows != height * width)
    throw std::logic_error("convolution shape: " + name);
  const int kernel = spec.shape[2];
  const int total_padding = padding == -1 ? 1 : 2 * padding;
  const int out_height =
      (height * upscale + total_padding - kernel) / stride + 1;
  const int out_width = (width * upscale + total_padding - kernel) / stride + 1;
  auto out = New(out_height * out_width, spec.shape[0]);
  const auto w = Weight(name + ".weight");
  Matrix bias;
  if (weights_.Contains(name + ".bias"))
    bias = Weight(name + ".bias");
  if (w.packed) {
    if (kernel != 3 ||
        !Convolve3(x.data, w.data, bias.data, out.data, height, width, x.cols,
                   out.cols, stream_, stride, padding, upscale))
      throw std::logic_error("unsupported Krea 2 packed convolution");
    Check(hipGetLastError());
    return out;
  }
  constexpr int tile = 1024;
  auto col = New(std::min(tile, out.rows), w.cols);
  for (int start = 0; start < out.rows; start += tile) {
    const int count = std::min(tile, out.rows - start);
    auto input = col.Slice(0, count);
    auto output = out.Slice(start, count);
    if (kernel != 3 ||
        !ExpandConvolution3(x.data, input.data, height, width, x.cols, stride,
                            std::max(0, padding), upscale, out_width, start,
                            count, stream_))
      Im2col<<<Blocks(input.size()), 256, 0, stream_>>>(
          Ptr(x), Ptr(input), height, width, x.cols, kernel, stride,
          std::max(0, padding), upscale, out_width, start, count);
    Matmul(input, w, output, bias.data ? &bias : nullptr, true);
  }
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::UnpackAndScaleLatents(const Matrix& packed, int grid_h,
                                      int grid_w, std::span<const float> mean,
                                      std::span<const float> stddev) {
  if (packed.rows != grid_h * grid_w || packed.cols != 64 ||
      mean.size() != 16 || stddev.size() != 16)
    throw std::logic_error("UnpackAndScaleLatents shape mismatch");
  auto m = UploadFloat(mean, 1, 16);
  auto s = UploadFloat(stddev, 1, 16);
  auto out = New((grid_h * 2) * (grid_w * 2), 16);
  UnpackScaleLatentsKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(packed), Ptr(out), reinterpret_cast<const float*>(m.data),
      reinterpret_cast<const float*>(s.data), grid_h, grid_w);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::ScaleAndPackLatents(const Matrix& unpacked, int grid_h,
                                    int grid_w, std::span<const float> mean,
                                    std::span<const float> stddev) {
  if (unpacked.rows != (grid_h * 2) * (grid_w * 2) || unpacked.cols != 16 ||
      mean.size() != 16 || stddev.size() != 16)
    throw std::logic_error("ScaleAndPackLatents shape mismatch");
  auto m = UploadFloat(mean, 1, 16);
  auto s = UploadFloat(stddev, 1, 16);
  auto out = New(grid_h * grid_w, 64);
  ScalePackLatentsKernel<<<Blocks(out.size()), 256, 0, stream_>>>(
      Ptr(unpacked), Ptr(out), reinterpret_cast<const float*>(m.data),
      reinterpret_cast<const float*>(s.data), grid_h, grid_w);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Euler(const Matrix& x, const Matrix& velocity, float dt) {
  if (x.rows != velocity.rows || x.cols != velocity.cols)
    throw std::logic_error("Euler shape mismatch");
  auto out = New(x.rows, x.cols);
  Elementwise<<<Blocks(x.size()), 256, 0, stream_>>>(
      Ptr(x), Ptr(velocity), Ptr(out), x.size(), 6, dt);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::Guidance(const Matrix& positive, const Matrix& negative,
                         float scale) {
  if (positive.rows != negative.rows || positive.cols != negative.cols)
    throw std::logic_error("Guidance shape mismatch");
  auto out = New(positive.rows, positive.cols);
  Elementwise<<<Blocks(positive.size()), 256, 0, stream_>>>(
      Ptr(positive), Ptr(negative), Ptr(out), positive.size(), 7, scale);
  Check(hipGetLastError());
  return out;
}

Matrix Runtime::NoiseMix(const Matrix& noise, const Matrix& image,
                         float sigma) {
  if (noise.rows != image.rows || noise.cols != image.cols)
    throw std::logic_error("NoiseMix shape mismatch");
  auto out = New(noise.rows, noise.cols);
  Elementwise<<<Blocks(noise.size()), 256, 0, stream_>>>(
      Ptr(noise), Ptr(image), Ptr(out), noise.size(), 8, sigma);
  Check(hipGetLastError());
  return out;
}

std::vector<float> Runtime::Download(const Matrix& matrix) {
  std::vector<std::uint16_t> host(matrix.size());
  Check(hipMemcpyAsync(host.data(), matrix.data, host.size() * 2,
                       hipMemcpyDeviceToHost, stream_));
  Synchronize();
  std::vector<float> values(host.size());
  for (std::size_t i = 0; i < host.size(); ++i) {
    const std::uint32_t bits = static_cast<std::uint32_t>(host[i]) << 16;
    values[i] = std::bit_cast<float>(bits);
  }
  return values;
}

void Runtime::Observe(const Observer& observer, std::string_view name,
                      const Matrix& matrix) {
  if (!observer.Wants(name))
    return;
  const auto values = Download(matrix);
  observer.write(name, values, matrix.rows, matrix.cols);
}

void Runtime::Synchronize() { Check(hipStreamSynchronize(stream_)); }

}  // namespace gufo::models::krea2::hip
