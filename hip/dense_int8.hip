#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "hip/bf16.hpp"
#include "hip/runtime.hpp"

namespace gufo::models::krea2::hip {
namespace {

using B = hip_bfloat16;
using FragI8 = __attribute__((ext_vector_type(4))) int;
using AccI32 = __attribute__((ext_vector_type(8))) int;

__device__ __forceinline__ FragI8 LoadI8(const std::int8_t* x) {
  union {
    FragI8 f;
    uint4 u;
  } value;
  value.u = *reinterpret_cast<const uint4*>(x);
  return value.f;
}

__device__ float ReduceMax256(float val, float* shared) {
  const int tid = threadIdx.x;
  shared[tid] = val;
  __syncthreads();
  if (tid < 128)
    shared[tid] = fmaxf(shared[tid], shared[tid + 128]);
  __syncthreads();
  if (tid < 64)
    shared[tid] = fmaxf(shared[tid], shared[tid + 64]);
  __syncthreads();
  val = tid < 32 ? fmaxf(shared[tid], shared[tid + 32]) : 0.0F;
#pragma unroll
  for (int stride = 16; stride; stride /= 2) {
    const float peer = __shfl_down(val, stride, 32);
    if (tid < stride)
      val = fmaxf(val, peer);
  }
  if (tid == 0)
    shared[0] = val;
  __syncthreads();
  return shared[0];
}

// Per-row symmetric INT8 quantization + PackDense16 layout:
// input[rows, cols] (BF16) -> output[cols/16, rows, 16] (int8) + scales[rows] (FP32).
// cols must be a multiple of 16.
template<bool ConvRot>
__global__ void QuantizePackInt8Kernel(const B* input, std::int8_t* output,
                                       float* scales, int rows, int cols) {
  __shared__ float scratch[256];
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const B* row_ptr = input + static_cast<std::size_t>(row) * cols;

  float amax = 0.0F;
  for (int c = tid; c < cols; c += 256)
    amax = fmaxf(amax, fabsf(float(row_ptr[c])));
  amax = ReduceMax256(amax, scratch);

  const float scale = ConvRot ? fmaxf(amax / 127.0F, 1e-30F)
                             : (amax > 1e-8F ? amax / 127.0F : 1.0F);
  const float inv_scale = amax > 1e-8F ? (127.0F / amax) : 0.0F;
  const float rounded_scale = ConvRot ? float(Bf16(scale)) : 1.0F;
  if (tid == 0)
    scales[row] = scale;

  const int k_blocks = cols / 16;
  for (int kb = tid; kb < k_blocks; kb += 256) {
    union {
      uint4 u;
      std::int8_t q[16];
    } pack;
    const B* src = row_ptr + kb * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float value = ConvRot ? float(Bf16(float(src[i]) / rounded_scale))
                                 : float(src[i]) * inv_scale;
      float v = rintf(value);
      v = fminf(127.0F, fmaxf(ConvRot ? -128.0F : -127.0F, v));
      pack.q[i] = static_cast<std::int8_t>(v);
    }
    *reinterpret_cast<uint4*>(output + static_cast<std::size_t>(kb) * rows * 16 +
                              static_cast<std::size_t>(row) * 16) = pack.u;
  }
}

// Comfy's regular Hadamard is the fourth Kronecker power of H4. In each
// radix-4 digit H4 has one minus sign, at the channel with both bits flipped.
__global__ void RotateConvRot256Kernel(const B* input, B* output) {
  __shared__ float tile[256];
  const int lane = threadIdx.x;
  const auto offset = static_cast<std::size_t>(blockIdx.x) * 256 + lane;
  float v = float(input[offset]);
#pragma unroll
  for (int stride = 1; stride < 256; stride *= 4) {
    tile[lane] = v;
    __syncthreads();
    v = (v + tile[lane ^ stride]) +
        (tile[lane ^ (2 * stride)] - tile[lane ^ (3 * stride)]);
    __syncthreads();
  }
  output[offset] = Bf16(v * (1.0F / 16));
}

__global__ void PackInt8Kernel(const uint4* input, uint4* output, int rows,
                               int tiles) {
  const auto index = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < static_cast<std::size_t>(rows) * tiles)
    output[(index % tiles) * rows + index / tiles] = input[index];
}

template<int BM, int BN, int WM, int WN, bool Ragged>
__launch_bounds__(WM * WN * 32) __global__
    void DenseProjectionInt8(const std::int8_t* w, const float* ws,
                             const std::int8_t* x, const float* xs, B* y,
                             int n, int m, int k) {
  constexpr int RS = BM / 16, TS = BN / 16, WRS = RS / WM, WTS = TS / WN;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, sl = lane % 16,
            wr = wave / WN, wt = wave % WN;
  const int rb = blockIdx.y * BM, tb = blockIdx.x * BN;
  AccI32 acc[WRS][WTS]{};
  FragI8 a[WRS], b[WTS];
  auto load_a = [&](int i, int ks) {
    return LoadI8(w + static_cast<std::size_t>(ks) * m * 16 +
                  (rb + (wr * WRS + i) * 16 + sl) * 16);
  };
  auto load_b = [&](int j, int ks) {
    int t = tb + (wt * WTS + j) * 16 + sl;
    if constexpr (Ragged)
      t = min(n - 1, t);
    return LoadI8(x + static_cast<std::size_t>(ks) * n * 16 + t * 16);
  };
#pragma unroll
  for (int i = 0; i < WRS; ++i)
    a[i] = load_a(i, 0);
#pragma unroll
  for (int j = 0; j < WTS; ++j)
    b[j] = load_b(j, 0);
  for (int ks = 0; ks < k / 16; ++ks) {
    const int next = min(ks + 1, k / 16 - 1);
#pragma unroll
    for (int j = 0; j < WTS; ++j) {
#pragma unroll
      for (int i = 0; i < WRS; ++i) {
        acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a[i], true, b[j], acc[i][j], false);
        if (j == WTS - 1)
          a[i] = load_a(i, next);
      }
      b[j] = load_b(j, next);
    }
  }
  float xsc[WTS];
#pragma unroll
  for (int j = 0; j < WTS; ++j) {
    int t = tb + (wt * WTS + j) * 16 + sl;
    if constexpr (Ragged)
      t = min(n - 1, t);
    xsc[j] = xs[t];
  }
#pragma unroll
  for (int i = 0; i < WRS; ++i) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int r = rb + (wr * WRS + i) * 16 + 2 * l + lane / 16;
      const float wsc = ws[r];
#pragma unroll
      for (int j = 0; j < WTS; ++j) {
        const int t = tb + (wt * WTS + j) * 16 + sl;
        if (!Ragged || t < n)
          y[static_cast<std::size_t>(t) * m + r] =
              Bf16(static_cast<float>(acc[i][j][l]) * wsc * xsc[j]);
      }
    }
  }
}

// Fused INT8 gate + up + SwiGLU outputting row-major BF16 [n, m].
template<int M, int N, int WM, int WN>
__launch_bounds__(WM * WN * 32) __global__
    void GatedProjectionInt8(const std::int8_t* g, const float* gs,
                             const std::int8_t* u, const float* us,
                             const std::int8_t* x, const float* xs, B* y,
                             int n, int m, int k) {
  constexpr int WR = M / (WM * 16), WT = N / (WN * 16);
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, sl = lane % 16,
            wr = wave / WN, wt = wave % WN, rb = blockIdx.y * M,
            tb = blockIdx.x * N;
  AccI32 ag[WR][WT]{}, au[WR][WT]{};
  FragI8 a[2][WR], b[WT];
  auto la = [&](const std::int8_t* w, int i, int ks) {
    return LoadI8(w + static_cast<std::size_t>(ks) * m * 16 +
                  (rb + (wr * WR + i) * 16 + sl) * 16);
  };
  auto lb = [&](int j, int ks) {
    return LoadI8(x + static_cast<std::size_t>(ks) * n * 16 +
                  min(n - 1, tb + (wt * WT + j) * 16 + sl) * 16);
  };
#pragma unroll
  for (int i = 0; i < WR; ++i) {
    a[0][i] = la(g, i, 0);
    a[1][i] = la(u, i, 0);
  }
#pragma unroll
  for (int j = 0; j < WT; ++j)
    b[j] = lb(j, 0);
  for (int ks = 0; ks < k / 16; ++ks) {
    const int next = min(ks + 1, k / 16 - 1);
#pragma unroll
    for (int j = 0; j < WT; ++j) {
#pragma unroll
      for (int i = 0; i < WR; ++i) {
        ag[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a[0][i], true, b[j], ag[i][j], false);
        au[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
            true, a[1][i], true, b[j], au[i][j], false);
        if (j == WT - 1) {
          a[0][i] = la(g, i, next);
          a[1][i] = la(u, i, next);
        }
      }
      b[j] = lb(j, next);
    }
  }
  float xsc[WT];
#pragma unroll
  for (int j = 0; j < WT; ++j)
    xsc[j] = xs[min(n - 1, tb + (wt * WT + j) * 16 + sl)];
#pragma unroll
  for (int i = 0; i < WR; ++i) {
#pragma unroll
    for (int z = 0; z < 8; ++z) {
      const int r = rb + (wr * WR + i) * 16 + 2 * z + lane / 16;
      const float gsc = gs[r];
      const float usc = us[r];
#pragma unroll
      for (int j = 0; j < WT; ++j) {
        const int t = tb + (wt * WT + j) * 16 + sl;
        if (t < n) {
          const auto gate =
              Bf16(static_cast<float>(ag[i][j][z]) * gsc * xsc[j]);
          const auto up = Bf16(static_cast<float>(au[i][j][z]) * usc * xsc[j]);
          y[static_cast<std::size_t>(t) * m + r] =
              Bf16(float(SiluBf16(gate)) * float(up));
        }
      }
    }
  }
}

}  // namespace

void QuantizePackInt8(const std::uint16_t* input, std::int8_t* output,
                      float* scales, int rows, int cols, hipStream_t stream) {
  QuantizePackInt8Kernel<false><<<rows, 256, 0, stream>>>(
      reinterpret_cast<const B*>(input), output, scales, rows, cols);
}

void PackInt8(const std::int8_t* input, std::int8_t* output, int rows,
              int cols, hipStream_t stream) {
  const int tiles = cols / 16;
  PackInt8Kernel<<<(static_cast<std::size_t>(rows) * tiles + 255) / 256,
                   256, 0, stream>>>(reinterpret_cast<const uint4*>(input),
                                      reinterpret_cast<uint4*>(output), rows,
                                      tiles);
}

void RotateConvRot256(const std::uint16_t* input, std::uint16_t* output,
                      int rows, int cols, hipStream_t stream) {
  RotateConvRot256Kernel<<<static_cast<std::size_t>(rows) * (cols / 256),
                           256, 0, stream>>>(reinterpret_cast<const B*>(input),
                                             reinterpret_cast<B*>(output));
}

void QuantizePackConvRot(const std::uint16_t* input, std::int8_t* output,
                         float* scales, int rows, int cols, hipStream_t stream) {
  QuantizePackInt8Kernel<true><<<rows, 256, 0, stream>>>(
      reinterpret_cast<const B*>(input), output, scales, rows, cols);
}

bool DenseInt8(const std::int8_t* weights, const float* w_scales,
               const std::int8_t* input, const float* x_scales,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream) {
  if (rows < 1 || channels < 256 || (channels % 128) != 0 || inner < 64 ||
      (inner % 16) != 0)
    return false;
  auto* y = reinterpret_cast<B*>(output);
  if (rows <= 64) {
    const dim3 grid((rows + 31) / 32, channels / 128);
    if (rows % 32)
      DenseProjectionInt8<128, 32, 2, 2, true>
          <<<grid, 128, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
    else
      DenseProjectionInt8<128, 32, 2, 2, false>
          <<<grid, 128, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
  } else if ((channels % 256) != 0) {
    const dim3 grid((rows + 127) / 128, channels / 128);
    if (rows % 128)
      DenseProjectionInt8<128, 128, 2, 2, true>
          <<<grid, 128, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
    else
      DenseProjectionInt8<128, 128, 2, 2, false>
          <<<grid, 128, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
  } else {
    const dim3 grid((rows + 127) / 128, channels / 256);
    if (rows % 128)
      DenseProjectionInt8<256, 128, 4, 2, true>
          <<<grid, 256, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
    else
      DenseProjectionInt8<256, 128, 4, 2, false>
          <<<grid, 256, 0, stream>>>(weights, w_scales, input, x_scales, y,
                                     rows, channels, inner);
  }
  return true;
}

bool DenseSwiGluInt8(const std::int8_t* gate, const float* gate_scales,
                     const std::int8_t* up, const float* up_scales,
                     const std::int8_t* input, const float* x_scales,
                     std::uint16_t* output, int rows, int channels, int inner,
                     hipStream_t stream) {
  if (rows < 1 || channels < 128 || (channels % 128) != 0 || inner < 64 ||
      (inner % 16) != 0)
    return false;
  auto* y = reinterpret_cast<B*>(output);
  if (rows <= 64)
    GatedProjectionInt8<128, 32, 4, 2>
        <<<dim3((rows + 31) / 32, channels / 128), 256, 0, stream>>>(
            gate, gate_scales, up, up_scales, input, x_scales, y, rows,
            channels, inner);
  else
    GatedProjectionInt8<128, 128, 4, 2>
        <<<dim3((rows + 127) / 128, channels / 128), 256, 0, stream>>>(
            gate, gate_scales, up, up_scales, input, x_scales, y, rows,
            channels, inner);
  return true;
}

}  // namespace gufo::models::krea2::hip
