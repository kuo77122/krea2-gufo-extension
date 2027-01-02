#ifndef GUFO_MODELS_KREA2_HIP_RUNTIME_HPP_
#define GUFO_MODELS_KREA2_HIP_RUNTIME_HPP_

#include <hip/hip_runtime_api.h>
#include <hipblas/hipblas.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "hip/blas.hpp"
#include "lora.hpp"
#include "model.hpp"
#include "weights.hpp"

namespace gufo::models::krea2::hip {

void Check(hipError_t status);

bool DenseShape(int channels, int inner);
void PackDense16(const std::uint16_t* input, std::uint16_t* output, int rows,
                 int cols, hipStream_t stream);
bool DenseBf16(const std::uint16_t* weights, const std::uint16_t* input,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
bool DenseSwiGlu(const std::uint16_t* gate, const std::uint16_t* up,
                 const std::uint16_t* input, std::uint16_t* output, int rows,
                 int channels, int inner, hipStream_t stream);

void QuantizePackInt8(const std::uint16_t* input, std::int8_t* output,
                      float* scales, int rows, int cols, hipStream_t stream);
void PackInt8(const std::int8_t* input, std::int8_t* output, int rows,
              int cols, hipStream_t stream);
void RotateConvRot256(const std::uint16_t* input, std::uint16_t* output,
                      int rows, int cols, hipStream_t stream);
void QuantizePackComfyInt8(const std::uint16_t* input, std::int8_t* output,
                          float* scales, int rows, int cols, hipStream_t stream);
bool DenseInt8(const std::int8_t* weights, const float* w_scales,
               const std::int8_t* input, const float* x_scales,
               std::uint16_t* output, int rows, int channels, int inner,
               hipStream_t stream);
bool DenseSwiGluInt8(const std::int8_t* gate, const float* gate_scales,
                     const std::int8_t* up, const float* up_scales,
                     const std::int8_t* input, const float* x_scales,
                     std::uint16_t* output, int rows, int channels, int inner,
                     hipStream_t stream);

void ErSdeUpdate(const std::uint16_t* x, const std::uint16_t* velocity,
                 const float* noise, float* history, float* derivative,
                 std::uint16_t* output, std::size_t count, ErSdeStep step,
                 hipStream_t stream);

bool Convolve3Shape(int channels, int output_channels);
bool Convolve3(const std::uint16_t* input, const std::uint16_t* weights,
               const std::uint16_t* bias, std::uint16_t* output, int height,
               int width, int channels, int output_channels, hipStream_t stream,
               int stride = 1, int padding = 1, int upscale = 1);
bool ExpandConvolution3(const std::uint16_t* input, std::uint16_t* output,
                        int height, int width, int channels, int stride,
                        int padding, int upscale, int output_width, int start,
                        int count, hipStream_t stream);

void ReorderHeads(const std::uint16_t* input, std::uint16_t* output, int rows,
                  int heads, int kv_heads, int dim, bool inverse,
                  hipStream_t stream);
void FusedAttention128(const std::uint16_t* queries, const std::uint16_t* keys,
                       const std::uint16_t* values, const std::uint16_t* gate,
                       std::uint16_t* output, int heads, int kv_heads, int rows,
                       int count, int query_start, hipStream_t stream,
                       int query_count, const int* limits = nullptr);

void LoraLowRank(hipblasHandle_t blas, float* weight, const float* up,
                 const float* down, int rows, int cols, int rank, float scale);
void LoraDora(float* weight, const float* delta, const float* magnitude,
              int rows, int cols, float strength, hipStream_t stream);

enum class Int8Input { kLegacy, kComfy, kConvRot };

struct Matrix {
  std::shared_ptr<void> owner;
  std::uint16_t* data{nullptr};
  std::shared_ptr<void> scale_owner;
  float* scales{nullptr};
  int rows{0};
  int cols{0};
  bool packed{false};
  bool int8{false};
  Int8Input int8_input{Int8Input::kLegacy};
  std::size_t size() const { return static_cast<std::size_t>(rows) * cols; }
  std::size_t byte_size() const {
    return size() * (int8 ? 1U : 2U) +
           (scales ? static_cast<std::size_t>(rows) * sizeof(float) : 0U);
  }
  Matrix Slice(int start, int count) const;
  Matrix Reshape(int r, int c) const;
};

enum class Norm { kLayer, kRms, kZeroRms, kVae };
enum class Activation { kSilu = 0, kGeluTanh = 1, kGelu = 2, kSigmoid = 3 };

class Runtime {
public:
  explicit Runtime(const Weights& weights, QuantMode quant = QuantMode::kBf16);
  ~Runtime();
  Runtime(const Runtime&) = delete;
  Runtime& operator=(const Runtime&) = delete;

  Matrix New(int rows, int cols);
  Matrix Upload(std::span<const float> values, int rows, int cols);
  /// FP32 device buffer; logical storage uses two BF16-sized slots per float.
  Matrix UploadFloat(std::span<const float> values, int rows, int cols);
  Matrix Weight(std::string_view name);
  /// FP32 weight buffer (used for Krea2RMSNorm weights and scale_shift_table).
  Matrix WeightFloat(std::string_view name);

  std::vector<std::string> SetLoras(
      std::map<std::string, std::vector<LoraTerm>, std::less<>> terms);
  bool UploadMissing(std::string_view prefix) { return UploadGroup(prefix); }

  Matrix Linear(const Matrix& x, const std::string& name);
  Matrix GatedLinear(const Matrix& x, const std::string& gate,
                     const std::string& up);
  Matrix Normalize(const Matrix& x, Norm kind, const std::string& weight = {},
                   float epsilon = 1e-6F, bool silu = false);
  /// Krea 2 zero-centered RMSNorm using exact FP32 weights:
  /// `(1 + w_fp32) * rms_norm(x_fp32, eps)` -> BF16.
  Matrix ZeroRmsNorm(const Matrix& x, const std::string& weight_name,
                     float epsilon = 1e-5F);
  /// Fused Krea2RMSNorm + adaptive modulation:
  /// `(1 + mod[scale_slot]) * rms_norm(x, 1 + w_fp32) + mod[shift_slot]`.
  /// `mod` is an FP32 matrix [num_slots, cols].
  Matrix ZeroRmsModulate(const Matrix& x, const std::string& norm_weight_name,
                         const Matrix& mod_fp32, int scale_slot, int shift_slot,
                         float epsilon = 1e-5F);
  /// Fused `h_out = h + mod[gate_slot] * delta` AND
  /// `norm_out = (1 + mod[scale_slot]) * ZeroRms(h_out, w) + mod[shift_slot]`.
  std::pair<Matrix, Matrix> GateResidualZeroRmsModulate(
      const Matrix& h, const Matrix& delta, const std::string& norm_weight_name,
      const Matrix& mod_fp32, int gate_slot, int scale_slot, int shift_slot,
      float epsilon = 1e-5F);
  /// Fused `h + mod[gate_slot] * delta` where `mod_fp32` is FP32 [num_slots, cols].
  Matrix GateResidualAdd(const Matrix& h, const Matrix& delta,
                         const Matrix& mod_fp32, int gate_slot);
  /// Build block modulation FP32 [6, 6144]: temb_mod_bf16[1, 6*6144] + table_fp32[6, 6144].
  Matrix BlockModulation(const Matrix& temb_mod, const std::string& table_name);
  /// Build final layer modulation FP32 [2, 6144]: temb_bf16[1, 6144] + table_fp32[2, 6144].
  Matrix FinalModulation(const Matrix& temb, const std::string& table_name);
  /// Fused Krea2RMSNorm(128, FP32 weight, eps=1e-5) + Flux-style interleaved RoPE.
  /// When `head_major=true`, writes directly in [heads, rows, 128] layout!
  Matrix ZeroRmsRotary128(const Matrix& x, const std::string& weight_name,
                          int heads, const Matrix& frequencies,
                          float epsilon = 1e-5F, bool head_major = false);
  Matrix Rope(const Matrix& x, int heads, int dim, const Matrix& frequencies,
              int mode);
  Matrix Activate(const Matrix& x, Activation activation);
  Matrix SwiGlu(const Matrix& gate, const Matrix& up);
  Matrix SigmoidMul(const Matrix& x, const Matrix& gate);
  Matrix Add(const Matrix& a, const Matrix& b);
  /// Native GQA FlashAttention (when dim==128 && k>=128) with optional fused
  /// row-major `gate` (`sigmoid(gate) * attn_out`). When `qk_head_major=true`,
  /// `q` and `k` are already in [heads, rows, 128] layout (skips ReorderHeads!).
  Matrix Attention(const Matrix& q, const Matrix& k, const Matrix& v, int heads,
                   int kv_heads, int dim,
                   const std::vector<int>& key_limits = {},
                   const Matrix* gate = nullptr, bool qk_head_major = false);
  /// Batched short-sequence self-attention across the 12 tapped text layers:
  /// q, k, v, gate have shape [tokens * layers, heads * 128] (layers=12, heads=20).
  Matrix LayerwiseAttention(const Matrix& q, const Matrix& k, const Matrix& v,
                            const Matrix& gate, int tokens, int layers,
                            int heads);
  /// Interleave `layers` matrices of shape [tokens, dim] into [tokens * layers, dim].
  Matrix StackTextLayers(std::span<const Matrix> layers);
  /// Collapse [tokens * layers, dim] -> [tokens, dim] via `projector.weight` [1, layers].
  Matrix ProjectTextLayers(const Matrix& x, const std::string& projector_name,
                           int tokens, int layers);

  Matrix Concat(std::span<const Matrix> matrices);
  Matrix Columns(const Matrix& x, int start, int count);
  Matrix Embed(const Matrix& weights, std::span<const std::uint32_t> ids);
  Matrix Conv(const Matrix& x, int height, int width, const std::string& name,
              int stride = 1, int padding = 1, int upscale = 1);
  /// Unpack [grid_h * grid_w, 64] -> [grid_h*2 * grid_w*2, 16] and apply x*std + mean.
  Matrix UnpackAndScaleLatents(const Matrix& packed, int grid_h, int grid_w,
                               std::span<const float> mean,
                               std::span<const float> stddev);
  /// Scale (x - mean)/std and pack [grid_h*2 * grid_w*2, 16] -> [grid_h * grid_w, 64].
  Matrix ScaleAndPackLatents(const Matrix& unpacked, int grid_h, int grid_w,
                             std::span<const float> mean,
                             std::span<const float> stddev);
  Matrix Euler(const Matrix& x, const Matrix& velocity, float dt);
  Matrix Guidance(const Matrix& positive, const Matrix& negative, float scale);
  Matrix NoiseMix(const Matrix& noise, const Matrix& image, float sigma);

  std::vector<float> Download(const Matrix& matrix);
  void Observe(const Observer& observer, std::string_view name,
               const Matrix& matrix);
  void Synchronize();
  void Evict(std::string_view prefix);
  void Trim();
  void SetCacheLimit(std::size_t bytes);
  std::size_t CachedBytes() const;
  std::size_t MissingBytes(std::string_view prefix) const;
  std::size_t WeightBytes() const { return weight_bytes_; }
  hipStream_t stream() const { return stream_; }

private:
  struct Pool;
  std::shared_ptr<Pool> pool_;
  const Weights& weights_;
  QuantMode quant_{QuantMode::kBf16};
  hipStream_t stream_{nullptr};
  hipblasHandle_t blas_{nullptr};
  Gemm gemm_;
  std::map<std::string, Matrix, std::less<>> device_weights_;
  std::map<std::string, Matrix, std::less<>> float_weights_;
  std::map<std::string, std::vector<LoraTerm>, std::less<>> loras_;
  struct ResidualLora {
    Matrix down, up;
    int base_row;
    float scale;
  };
  std::map<std::string, std::vector<ResidualLora>, std::less<>> residual_loras_;
  std::vector<std::string> prefetched_groups_;
  Matrix packed_source_, packed_input_;
  Matrix int8_source_, int8_input_;
  std::size_t weight_bytes_{0};
  std::array<void*, 2> staging_{};
  std::array<hipEvent_t, 2> staging_done_{};

  struct StagedWeight {
    Matrix m, raw;
  };
  Matrix Raw(std::size_t bytes);
  Matrix PackedInput(const Matrix& x);
  Matrix PackedInt8Input(const Matrix& x, Int8Input format);
  void UploadMapped(void* device, const void* host, std::size_t bytes);
  StagedWeight Stage(const krea2::Weight& w);
  bool UploadGroup(std::string_view prefix);
  Matrix Store(std::string_view name, const krea2::Weight& w,
               StagedWeight target);
  void MergeLoras(Matrix& weight, std::span<const LoraTerm> terms);
  void ApplyResidualLoras(const Matrix& input, Matrix& output,
                          std::string_view weight_name);
  void Matmul(const Matrix& x, const Matrix& w, Matrix& output,
              const Matrix* bias = nullptr, bool convolution = false);
};

}  // namespace gufo::models::krea2::hip

#endif
