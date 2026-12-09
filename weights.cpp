#include "weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <gufo/ext/mapped_prefetch.hpp>
#include <gufo/ext/platform/mapped_file.hpp>
#include <gufo/ext/safetensors.hpp>
#include <limits>
#include <set>
#include <span>
#include <stdexcept>

namespace gufo::models::krea2 {
namespace {

std::size_t Integer(const json::Value& value) {
  const double number = value.as_double(-1);
  if (!value.is_number() || !std::isfinite(number) || number < 0 ||
      number > (1ULL << 40) ||
      number != static_cast<double>(static_cast<std::uint64_t>(number)))
    throw std::runtime_error("invalid Krea 2 integer metadata");
  return static_cast<std::size_t>(number);
}

void Boolean(const json::Value& object, std::string_view key, bool expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_bool() || value->as_bool() != expected)
    throw std::runtime_error("unsupported Krea 2 configuration: " +
                             std::string(key));
}

void Equal(const json::Value& object, std::string_view key, double expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_number() || value->as_double() != expected)
    throw std::runtime_error("unsupported Krea 2 configuration: " +
                             std::string(key));
}

void ArrayEqual(const json::Value& object, std::string_view key,
                std::initializer_list<int> expected) {
  const auto* value = object.find(std::string(key));
  if (!value || !value->is_array() || value->size() != expected.size())
    throw std::runtime_error("invalid Krea 2 array: " + std::string(key));
  std::size_t index = 0;
  for (int item : expected) {
    if (Integer(value->items()[index++]) != static_cast<std::size_t>(item))
      throw std::runtime_error("unsupported Krea 2 array: " + std::string(key));
  }
}

SamplingConfig ReadSamplingConfig(const json::Value& index,
                                  const json::Value& scheduler) {
  SamplingConfig result;
  if (const auto* distilled = index.find("is_distilled");
      distilled && distilled->is_bool())
    result.is_distilled = distilled->as_bool();
  else
    result.is_distilled = false;
  if (scheduler.member_str("_class_name") != "FlowMatchEulerDiscreteScheduler")
    throw std::runtime_error("unsupported Krea 2 scheduler");
  if (const auto* v = scheduler.find("base_image_seq_len"); v && v->is_number())
    result.base_image_seq_len = static_cast<int>(v->as_double());
  if (const auto* v = scheduler.find("max_image_seq_len"); v && v->is_number())
    result.max_image_seq_len = static_cast<int>(v->as_double());
  if (const auto* v = scheduler.find("base_shift"); v && v->is_number())
    result.base_shift = v->as_double();
  if (const auto* v = scheduler.find("max_shift"); v && v->is_number())
    result.max_shift = v->as_double();
  if (const auto* v = scheduler.find("num_train_timesteps");
      v && v->is_number())
    result.num_train_timesteps = static_cast<int>(v->as_double());
  if (scheduler.member_str("time_shift_type") != "exponential")
    throw std::runtime_error("unsupported Krea 2 flow schedule");
  for (const char* key :
       {"invert_sigmas", "stochastic_sampling", "use_beta_sigmas",
        "use_exponential_sigmas", "use_karras_sigmas"})
    Boolean(scheduler, key, false);
  return result;
}

}  // namespace

json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  const auto size = in.tellg();
  if (!in || size <= 0 || size > (64 << 20))
    throw std::runtime_error("cannot read Krea 2 metadata: " + path.string());
  std::string data(static_cast<std::size_t>(size), '\0');
  in.seekg(0);
  if (!in.read(data.data(), size))
    throw std::runtime_error("truncated Krea 2 metadata: " + path.string());
  return json::parse(data);
}

Weights::Weights(const std::filesystem::path& root) {
  const auto index = ReadJson(root / "model_index.json");
  if (index.member_str("_class_name") != "Krea2Pipeline")
    throw std::runtime_error("expected a Krea2Pipeline Diffusers directory");
  if (const auto* ps = index.find("patch_size"); ps && ps->is_number()) {
    if (ps->as_double() != 2.0)
      throw std::runtime_error("unsupported Krea 2 patch_size");
  }
  if (const auto* layers = index.find("text_encoder_select_layers");
      layers && layers->is_array() && !layers->items().empty()) {
    for (const auto& item : layers->items())
      text_select_layers_.push_back(static_cast<int>(Integer(item)));
  } else {
    text_select_layers_ = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};
  }
  if (text_select_layers_.size() != 12)
    throw std::runtime_error("Krea 2 expects 12 selected text encoder layers");

  const auto dit = ReadJson(root / "transformer/config.json");
  for (auto [key, value] : {std::pair{"num_layers", 28.0},
                            {"num_attention_heads", 48.0},
                            {"num_key_value_heads", 12.0},
                            {"attention_head_dim", 128.0},
                            {"in_channels", 64.0},
                            {"intermediate_size", 16384.0},
                            {"timestep_embed_dim", 256.0},
                            {"text_hidden_dim", 2560.0},
                            {"num_text_layers", 12.0},
                            {"text_num_attention_heads", 20.0},
                            {"text_num_key_value_heads", 20.0},
                            {"text_intermediate_size", 6912.0},
                            {"num_layerwise_text_blocks", 2.0},
                            {"num_refiner_text_blocks", 2.0},
                            {"rope_theta", 1000.0},
                            {"norm_eps", 1e-5}})
    Equal(dit, key, value);
  ArrayEqual(dit, "axes_dims_rope", {32, 48, 48});
  num_dit_layers_ = 28;

  const auto text = ReadJson(root / "text_encoder/config.json");
  if (text.member_str("model_type") != "qwen3_vl")
    throw std::runtime_error("expected Qwen3-VL text encoder for Krea 2");
  const auto* tc = text.find("text_config");
  if (!tc)
    throw std::runtime_error("missing Qwen3-VL text_config");
  for (auto [key, value] : {std::pair{"hidden_size", 2560.0},
                            {"intermediate_size", 9728.0},
                            {"num_hidden_layers", 36.0},
                            {"num_attention_heads", 32.0},
                            {"num_key_value_heads", 8.0},
                            {"head_dim", 128.0},
                            {"vocab_size", 151936.0}})
    Equal(*tc, key, value);
  Equal(*tc, "rms_norm_eps", 1e-6);
  Boolean(*tc, "attention_bias", false);
  if (tc->member_str("hidden_act") != "silu")
    throw std::runtime_error("unsupported Qwen3-VL text activation");

  vae_config_ = ReadJson(root / "vae/config.json");
  for (auto [key, value] : {std::pair{"z_dim", 16.0},
                            {"base_dim", 96.0},
                            {"input_channels", 3.0},
                            {"num_res_blocks", 2.0}})
    Equal(vae_config_, key, value);
  ArrayEqual(vae_config_, "dim_mult", {1, 2, 4, 4});
  for (const char* key : {"latents_mean", "latents_std"}) {
    const auto* values = vae_config_.find(key);
    if (!values || !values->is_array() || values->size() != 16)
      throw std::runtime_error("invalid Krea 2 VAE latent normalization");
    for (const auto& value : values->items())
      if (!value.is_number() || !std::isfinite(value.as_double()) ||
          (std::string_view(key) == "latents_std" && value.as_double() <= 0))
        throw std::runtime_error("invalid Krea 2 VAE latent normalization");
  }

  const auto scheduler = ReadJson(root / "scheduler/scheduler_config.json");
  sampling_ = ReadSamplingConfig(index, scheduler);

  // Load text_encoder (skip unused visual.* tensors) and transformer.
  for (const auto& [component, filename, skip_visual] :
       {std::tuple{"text_encoder", "model.safetensors", true},
        std::tuple{"transformer", "diffusion_pytorch_model.safetensors",
                   false}}) {
    const auto single = root / component / filename;
    if (std::filesystem::exists(single)) {
      Load(single, std::string(component) + ".", skip_visual, false);
      continue;
    }
    const auto manifest =
        ReadJson(root / component / (std::string(filename) + ".index.json"));
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight map for " +
                               std::string(component));
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      (void)name;
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      shards.insert(file.str());
    }
    for (const auto& shard : shards)
      Load(root / component / shard, std::string(component) + ".", skip_visual,
           false);
  }

  if (Contains("text_encoder.model.language_model.embed_tokens.weight")) {
    text_encoder_prefix_ = "text_encoder.model.language_model.";
  } else if (Contains("text_encoder.language_model.embed_tokens.weight")) {
    text_encoder_prefix_ = "text_encoder.language_model.";
  } else {
    throw std::runtime_error(
        "cannot locate Qwen3-VL language_model.embed_tokens.weight");
  }

  Load(root / "vae/diffusion_pytorch_model.safetensors", "vae.", false, true);
}

void Weights::Load(const std::filesystem::path& path, const std::string& prefix,
                   bool skip_visual, bool is_vae) {
  std::string open_error;
  auto mapped = std::make_shared<platform::ReadOnlyMappedFile>(
      platform::ReadOnlyMappedFile::Open(path, &open_error));
  if (!mapped->valid())
    throw std::runtime_error("cannot open " + path.string() +
                             (open_error.empty() ? "" : ": " + open_error));
  const auto size = mapped->size();
  const void* data = mapped->data();
  const auto file = mapped->PlatformHandle();
  safetensors::Header header;
  try {
    header = safetensors::Parse(
        std::span(static_cast<const std::byte*>(data), size));
  } catch (const safetensors::Error& error) {
    throw std::runtime_error(path.string() + ": " + error.what());
  }
  for (const auto& entry : header.tensors) {
    const auto& name = entry.name;
    if (skip_visual &&
        (name.starts_with("visual.") || name.starts_with("model.visual."))) {
      continue;
    }
    // Skip unused temporal convolutions in VAE (single-frame image inference).
    if (is_vae && name.find(".time_conv.") != std::string::npos) {
      continue;
    }
    if (entry.dtype != safetensors::Dtype::kBF16 &&
        entry.dtype != safetensors::Dtype::kF32)
      throw std::runtime_error("unsupported Krea 2 weight dtype " +
                               std::string(safetensors::Name(entry.dtype)) +
                               " for " + name);
    if (entry.begin == entry.end)
      throw std::runtime_error(path.string() + ": " + name +
                               ": tensor has no elements");
    Weight weight;
    weight.bf16 = entry.dtype == safetensors::Dtype::kBF16;
    for (const auto dim : entry.shape)
      weight.shape.push_back(static_cast<int>(dim));
    // Collapse 5D VAE causal Conv3d weights [C_out, C_in, k_t, k_h, k_w] into
    // 4D Conv2d [C_out, C_in, k_h, k_w] taking slice t = k_t - 1.
    if (is_vae && weight.shape.size() == 5) {
      weight.temporal_kernel = weight.shape[2];
      weight.temporal_slice = weight.shape[2] - 1;
      weight.shape = {weight.shape[0], weight.shape[1], weight.shape[3],
                      weight.shape[4]};
    }
    weight.offset = header.payload_offset + entry.begin;
    weight.data = static_cast<const char*>(data) + weight.offset;
    weight.bytes = entry.end - entry.begin;
    weight.file = static_cast<std::uint32_t>(files_.size());
    if (!weights_.emplace(prefix + name, std::move(weight)).second)
      throw std::runtime_error("duplicate tensor " + name);
  }
  mappings_.push_back(std::move(mapped));
  regions_.emplace_back(static_cast<const std::byte*>(data), size);
  files_.push_back({.data = data,
                    .size = size,
                    .file_descriptor = file,
                    .source_path = path});
}

void Weights::Prefetch(std::string_view prefix) const {
  for (const auto region : regions_) {
    const auto base = reinterpret_cast<std::uintptr_t>(region.data());
    std::size_t begin = region.size(), end = 0;
    for (auto it = weights_.lower_bound(prefix);
         it != weights_.end() && it->first.starts_with(prefix); ++it) {
      const auto address = reinterpret_cast<std::uintptr_t>(it->second.data);
      if (address < base || address - base >= region.size())
        continue;
      const auto offset = address - base;
      begin = std::min(begin, offset);
      end = std::max(end, offset + it->second.bytes);
    }
    if (end > begin)
      core::PrefaultMappedRange(region.data() + begin, end - begin);
  }
}

std::vector<std::pair<std::string_view, const Weight*>> Weights::Group(
    std::string_view prefix) const {
  std::vector<std::pair<std::string_view, const Weight*>> group;
  for (auto it = weights_.lower_bound(prefix);
       it != weights_.end() && it->first.starts_with(prefix); ++it)
    group.emplace_back(it->first, &it->second);
  return group;
}

const Weight& Weights::Get(std::string_view name) const {
  const auto it = weights_.find(name);
  if (it == weights_.end())
    throw std::runtime_error("missing Krea 2 tensor " + std::string(name));
  return it->second;
}

bool Weights::Contains(std::string_view name) const {
  return weights_.contains(name);
}

}  // namespace gufo::models::krea2
