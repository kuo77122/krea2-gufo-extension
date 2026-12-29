#ifndef GUFO_MODELS_KREA2_WEIGHTS_HPP_
#define GUFO_MODELS_KREA2_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/json.hpp>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "model.hpp"

namespace gufo::platform {
class ReadOnlyMappedFile;
}

namespace gufo::models::krea2 {

struct Weight {
  std::vector<int> shape;
  const char* data{nullptr};
  std::size_t offset{0};
  std::size_t bytes{0};
  std::uint32_t file{0};
  bool bf16{false};
  // Non-null only for native group-256 ConvRot INT8 weights. The scales
  // are [out, 1] F32 in the same mapped file; the address need not be aligned.
  const char* convrot_scales{nullptr};
  const char* fp8_scale{nullptr};
  /// For VAE 3D causal conv weights [C_out, C_in, k_t, k_h, k_w] at T=1:
  /// we collapse the temporal axis by picking slice `temporal_slice` (k_t - 1).
  int temporal_kernel{1};
  int temporal_slice{0};
};

json::Value ReadJson(const std::filesystem::path& path);

class Weights {
public:
  explicit Weights(const std::filesystem::path& root,
                   const std::filesystem::path& transformer_override = {});
  const Weight& Get(std::string_view name) const;
  bool Contains(std::string_view name) const;
  void Prefetch(std::string_view prefix) const;
  std::vector<std::pair<std::string_view, const Weight*>> Group(
      std::string_view prefix) const;
  const json::Value& VaeConfig() const { return vae_config_; }
  const std::filesystem::path& ComfyTokenizer() const { return comfy_tokenizer_; }
  const SamplingConfig& Sampling() const { return sampling_; }
  const std::vector<int>& TextSelectLayers() const {
    return text_select_layers_;
  }
  int NumDitLayers() const { return num_dit_layers_; }
  std::string TextEncoderPrefix() const { return text_encoder_prefix_; }
  std::span<const core::GgufMappedRegion> Files() const { return files_; }

private:
  void Load(const std::filesystem::path& path, const std::string& prefix,
            bool skip_visual = false, bool is_vae = false,
            bool remap_comfy_dit = false, bool comfy_components = false);
  std::vector<std::shared_ptr<platform::ReadOnlyMappedFile>> mappings_;
  std::vector<std::span<const std::byte>> regions_;
  std::vector<core::GgufMappedRegion> files_;
  std::map<std::string, Weight, std::less<>> weights_;
  json::Value vae_config_;
  std::filesystem::path comfy_tokenizer_;
  SamplingConfig sampling_;
  std::vector<int> text_select_layers_;
  int num_dit_layers_{28};
  std::string text_encoder_prefix_{"text_encoder.language_model."};
};

}  // namespace gufo::models::krea2

#endif
