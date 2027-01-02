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

std::string_view RemapComfyBlockSuffix(std::string_view suffix) {
  static constexpr std::pair<std::string_view, std::string_view> kMap[] = {
      {"attn.wq.weight", "attn.to_q.weight"},
      {"attn.wk.weight", "attn.to_k.weight"},
      {"attn.wv.weight", "attn.to_v.weight"},
      {"attn.wo.weight", "attn.to_out.0.weight"},
      {"attn.gate.weight", "attn.to_gate.weight"},
      {"attn.qknorm.qnorm.scale", "attn.norm_q.weight"},
      {"attn.qknorm.knorm.scale", "attn.norm_k.weight"},
      {"mlp.gate.weight", "ff.gate.weight"},
      {"mlp.up.weight", "ff.up.weight"},
      {"mlp.down.weight", "ff.down.weight"},
      {"prenorm.scale", "norm1.weight"},
      {"postnorm.scale", "norm2.weight"},
      {"mod.lin", "scale_shift_table"},
  };
  for (const auto& [src, dst] : kMap)
    if (suffix == src)
      return dst;
  return suffix;
}

std::string RemapComfyDitName(std::string_view raw) {
  std::string_view name = raw;
  if (name.starts_with("model.diffusion_model."))
    name.remove_prefix(std::string_view("model.diffusion_model.").size());
  else if (name.starts_with("diffusion_model."))
    name.remove_prefix(std::string_view("diffusion_model.").size());

  static constexpr std::pair<std::string_view, std::string_view> kTopLevel[] = {
      {"first.weight", "img_in.weight"},
      {"first.bias", "img_in.bias"},
      {"last.linear.weight", "final_layer.linear.weight"},
      {"last.linear.bias", "final_layer.linear.bias"},
      {"last.norm.scale", "final_layer.norm.weight"},
      {"last.modulation.lin", "final_layer.scale_shift_table"},
      {"tmlp.0.weight", "time_embed.linear_1.weight"},
      {"tmlp.0.bias", "time_embed.linear_1.bias"},
      {"tmlp.2.weight", "time_embed.linear_2.weight"},
      {"tmlp.2.bias", "time_embed.linear_2.bias"},
      {"tproj.1.weight", "time_mod_proj.weight"},
      {"tproj.1.bias", "time_mod_proj.bias"},
      {"txtmlp.0.scale", "txt_in.norm.weight"},
      {"txtmlp.1.weight", "txt_in.linear_1.weight"},
      {"txtmlp.1.bias", "txt_in.linear_1.bias"},
      {"txtmlp.3.weight", "txt_in.linear_2.weight"},
      {"txtmlp.3.bias", "txt_in.linear_2.bias"},
      {"txtfusion.projector.weight", "text_fusion.projector.weight"},
  };
  for (const auto& [src, dst] : kTopLevel)
    if (name == src)
      return std::string(dst);

  static constexpr std::pair<std::string_view, std::string_view> kBlocks[] = {
      {"blocks.", "transformer_blocks."},
      {"txtfusion.layerwise_blocks.", "text_fusion.layerwise_blocks."},
      {"txtfusion.refiner_blocks.", "text_fusion.refiner_blocks."},
  };
  for (const auto& [src_prefix, dst_prefix] : kBlocks) {
    if (!name.starts_with(src_prefix))
      continue;
    const auto rest = name.substr(src_prefix.size());
    const auto dot = rest.find('.');
    if (dot == std::string_view::npos)
      break;
    const auto index_str = rest.substr(0, dot);
    const auto suffix = rest.substr(dot + 1);
    return std::string(dst_prefix) + std::string(index_str) + "." +
           std::string(RemapComfyBlockSuffix(suffix));
  }
  return std::string(name);
}

// Wan VAE's sequential modules correspond to the existing single-frame VAE
// operations. With no past frame only the last causal kernel slice contributes.
std::string RemapWanVaeName(std::string name) {
  if (name.starts_with("conv1."))
    return "quant_conv." + name.substr(6);
  if (name.starts_with("conv2."))
    return "post_quant_conv." + name.substr(6);
  for (const std::string_view side : {"encoder", "decoder"}) {
    const std::string p = std::string(side) + ".";
    for (const auto& [comfy, native] :
         {std::pair{"conv1.", "conv_in."}, {"head.0.", "norm_out."},
          {"head.2.", "conv_out."}, {"middle.0.", "mid_block.resnets.0."},
          {"middle.1.", "mid_block.attentions.0."},
          {"middle.2.", "mid_block.resnets.1."}})
      if (name.starts_with(p + comfy)) {
        name = p + native + name.substr(p.size() + std::strlen(comfy));
        break;
      }
  }
  if (name.starts_with("encoder.downsamples."))
    name.replace(0, std::strlen("encoder.downsamples."), "encoder.down_blocks.");
  if (name.starts_with("decoder.upsamples.")) {
    constexpr auto start = std::string_view("decoder.upsamples.").size();
    const auto end = name.find('.', start);
    if (end == std::string::npos)
      throw std::runtime_error("invalid Wan VAE tensor: " + name);
    const int n = std::stoi(name.substr(start, end - start));
    const std::string block = "decoder.up_blocks." + std::to_string(n / 4);
    name = block + (n % 4 == 3 ? ".upsamplers.0" :
                    ".resnets." + std::to_string(n % 4)) + name.substr(end);
  }
  for (const auto& [comfy, native] :
       {std::pair{".residual.0.", ".norm1."},
        {".residual.2.", ".conv1."}, {".residual.3.", ".norm2."},
        {".residual.6.", ".conv2."}, {".shortcut.", ".conv_shortcut."}})
    if (const auto pos = name.find(comfy); pos != std::string::npos) {
      name.replace(pos, std::strlen(comfy), native);
      break;
    }
  return name;
}

json::Value Wan21LatentConfig() {
  // ComfyUI b0b74356, comfy/latent_formats.py, Wan21.
  json::Value out = json::Value::object();
  out["latents_mean"] = json::Value::array();
  out["latents_std"] = json::Value::array();
  for (auto v : {-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517,
                 1.5508, 0.4134, -0.0715, 0.5517, -0.3632, -0.1922,
                 -0.9497, 0.2503, -0.2921})
    out["latents_mean"].push_back(v);
  for (auto v : {2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052,
                 2.0743, 3.2687, 2.1526, 2.8652, 1.5579, 1.6382,
                 1.1253, 2.8251, 1.9160})
    out["latents_std"].push_back(v);
  return out;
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

Weights::Weights(const std::filesystem::path& root,
                 const std::filesystem::path& transformer_override) {
  if (std::filesystem::exists(root / "krea2_comfyui.json")) {
    if (!transformer_override.empty())
      throw std::invalid_argument(
          "--krea2-transformer cannot override krea2_comfyui.json");
    const auto index = ReadJson(root / "krea2_comfyui.json");
    const auto model = index.member_str("model");
    if (model != "krea-2-turbo" && model != "krea-2-raw")
      throw std::runtime_error("krea2_comfyui.json requires model krea-2-turbo or krea-2-raw");
    const auto file = [&](const char* key) {
      const auto value = index.member_str(key);
      if (value.empty())
        throw std::runtime_error(std::string("krea2_comfyui.json requires ") + key);
      return root / value;
    };
    comfy_tokenizer_ = file("tokenizer");
    text_encoder_prefix_ = "text_encoder.model.";
    text_select_layers_ = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};
    vae_config_ = Wan21LatentConfig();
    sampling_.is_distilled = model == "krea-2-turbo";

    Load(file("transformer"), "transformer.", false, false, true);
    Load(file("text_encoder"), "text_encoder.", true, false, false, true);
    Load(file("vae"), "vae.", false, true, false, true);
    for (const std::string_view name :
         {"transformer.img_in.weight", "transformer.final_layer.linear.weight",
          "transformer.text_fusion.projector.weight",
          "transformer.transformer_blocks.27.attn.to_q.weight",
          "text_encoder.model.embed_tokens.weight",
          "text_encoder.model.layers.34.mlp.down_proj.weight",
          "vae.encoder.conv_in.weight", "vae.decoder.conv_out.weight"})
      (void)Get(name);
    return;
  }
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

  const auto load_dir = [&](const std::filesystem::path& dir,
                            const std::string& filename,
                            const std::string& prefix, bool skip_visual,
                            bool remap_comfy_dit) {
    const auto single = dir / filename;
    if (std::filesystem::exists(single)) {
      Load(single, prefix, skip_visual, false, remap_comfy_dit);
      return;
    }
    const auto manifest = ReadJson(dir / (filename + ".index.json"));
    const auto* weight_map = manifest.find("weight_map");
    if (!weight_map || !weight_map->is_object())
      throw std::runtime_error("missing safetensors weight map in " +
                               dir.string());
    std::set<std::string> shards;
    for (const auto& [name, file] : weight_map->members()) {
      (void)name;
      if (!file.is_string() ||
          std::filesystem::path(file.str()).filename().string() != file.str())
        throw std::runtime_error("invalid safetensors shard path");
      shards.insert(file.str());
    }
    for (const auto& shard : shards)
      Load(dir / shard, prefix, skip_visual, false, remap_comfy_dit);
  };

  // Load text_encoder (skip unused visual.* tensors).
  load_dir(root / "text_encoder", "model.safetensors", "text_encoder.", true,
           false);

  // Load transformer either from explicit override (single file or directory,
  // Diffusers or ComfyUI format) or from root/transformer.
  if (!transformer_override.empty()) {
    if (!std::filesystem::exists(transformer_override))
      throw std::runtime_error("Krea 2 transformer override not found: " +
                               transformer_override.string());
    if (std::filesystem::is_directory(transformer_override)) {
      load_dir(transformer_override, "diffusion_pytorch_model.safetensors",
               "transformer.", false, true);
    } else {
      Load(transformer_override, "transformer.", false, false, true);
    }
  } else {
    load_dir(root / "transformer", "diffusion_pytorch_model.safetensors",
             "transformer.", false, true);
  }

  for (std::string_view required :
       {"transformer.img_in.weight",
        "transformer.final_layer.linear.weight",
        "transformer.transformer_blocks.0.attn.to_q.weight",
        "transformer.transformer_blocks.27.attn.to_q.weight",
        "transformer.text_fusion.projector.weight"}) {
    if (!Contains(required))
      throw std::runtime_error(
          "Krea 2 transformer checkpoint missing required tensor: " +
          std::string(required));
  }

  if (Contains("text_encoder.model.language_model.embed_tokens.weight")) {
    text_encoder_prefix_ = "text_encoder.model.language_model.";
  } else if (Contains("text_encoder.language_model.embed_tokens.weight")) {
    text_encoder_prefix_ = "text_encoder.language_model.";
  } else {
    throw std::runtime_error(
        "cannot locate Qwen3-VL language_model.embed_tokens.weight");
  }

  Load(root / "vae/diffusion_pytorch_model.safetensors", "vae.", false, true,
       false);
}

void Weights::Load(const std::filesystem::path& path, const std::string& prefix,
                   bool skip_visual, bool is_vae, bool remap_comfy_dit,
                   bool comfy_components) {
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
  using safetensors::Dtype;
  const char* payload = static_cast<const char*>(data) + header.payload_offset;
  std::map<std::string_view, const safetensors::Tensor*, std::less<>> tensors;
  for (const auto& entry : header.tensors)
    tensors.emplace(entry.name, &entry);
  const auto lookup = [&](const std::string& key) -> const safetensors::Tensor* {
    const auto it = tensors.find(key);
    return it == tensors.end() ? nullptr : it->second;
  };
  const json::Value quant_metadata = [&] {
    if (remap_comfy_dit)
      for (const auto& [key, value] : header.metadata)
        if (key == "_quantization_metadata") {
          auto metadata = json::parse(value);
          const auto* layers = metadata.find("layers");
          if (metadata.member_str("format_version") != "1.0" ||
              !layers || !layers->is_object())
            throw std::runtime_error(path.string() +
                                     ": unsupported ConvRot metadata version");
          return metadata;
        }
    return json::Value{};
  }();
  const auto* quant_layers = quant_metadata.find("layers");
  const auto read_rotation = [](const json::Value& marker,
                                std::string_view name) {
    const auto* rotate = marker.find("convrot");
    const auto* group = marker.find("convrot_groupsize");
    const auto* full = marker.find("full_precision_matrix_mult");
    const bool convrot = rotate && rotate->as_bool();
    if (marker.member_str("format") != "int8_tensorwise" ||
        (rotate && !rotate->is_bool()) ||
        (convrot && (!group || !group->is_number() || group->as_double() != 256)) ||
        (full && (!full->is_bool() || full->as_bool())))
      throw std::runtime_error("unsupported Krea 2 INT8 format for " +
                               std::string(name));
    return convrot;
  };
  if (quant_layers)
    for (const auto& [layer, marker] : quant_layers->members()) {
      (void)read_rotation(marker, layer);
      const auto* weight = lookup(layer + ".weight");
      if (!weight || weight->dtype != Dtype::kI8)
        throw std::runtime_error("missing Krea 2 ConvRot INT8 weight for " + layer);
    }
  for (const auto& entry : header.tensors) {
    const std::string name = remap_comfy_dit ? RemapComfyDitName(entry.name)
                           : is_vae && comfy_components ? RemapWanVaeName(entry.name)
                           : entry.name;
    if (skip_visual &&
        (name.starts_with("visual.") || name.starts_with("model.visual."))) {
      continue;
    }
    // Skip unused temporal convolutions in VAE (single-frame image inference).
    if (is_vae && name.find(".time_conv.") != std::string::npos) {
      continue;
    }
    const bool comfy_text = comfy_components && skip_visual;
    if (comfy_text && !name.starts_with("model."))
      continue;
    if ((remap_comfy_dit || comfy_text) &&
        (entry.name.ends_with(".comfy_quant") ||
         entry.name.ends_with(".weight_scale"))) {
      const std::string_view suffix = entry.name.ends_with(".comfy_quant")
                                          ? ".comfy_quant" : ".weight_scale";
      const auto* base =
          lookup(entry.name.substr(0, entry.name.size() - suffix.size()) +
                 ".weight");
      if (!base || base->dtype != (comfy_text ? Dtype::kF8E4M3 : Dtype::kI8))
        throw std::runtime_error("unexpected Krea 2 quantization tensor " +
                                 entry.name);
      continue;
    }
    const bool int8 = remap_comfy_dit && entry.dtype == Dtype::kI8 &&
                       entry.name.ends_with(".weight");
    const bool fp8 = comfy_text && entry.dtype == Dtype::kF8E4M3 &&
                     entry.name.ends_with(".weight");
    if (!int8 && !fp8 && entry.dtype != Dtype::kBF16 &&
        entry.dtype != Dtype::kF16 && entry.dtype != Dtype::kF32)
      throw std::runtime_error("unsupported Krea 2 weight dtype " +
                               std::string(safetensors::Name(entry.dtype)) +
                               " for " + entry.name);
    if (entry.begin == entry.end)
      throw std::runtime_error(path.string() + ": " + entry.name +
                               ": tensor has no elements");
    Weight weight;
    weight.bf16 = entry.dtype == Dtype::kBF16;
    weight.fp16 = entry.dtype == Dtype::kF16;
    if (int8) {
      const auto layer = entry.name.substr(0, entry.name.size() - 7);
      const auto* marker = lookup(layer + ".comfy_quant");
      const auto* scales = lookup(layer + ".weight_scale");
      if (entry.shape.size() != 2 || entry.shape[0] < 256 ||
          entry.shape[0] % 128 != 0 || entry.shape[1] < 64 ||
          entry.shape[1] % 16 != 0 || lookup(layer + ".bias") ||
          !scales || scales->dtype != Dtype::kF32 ||
          (!scales->shape.empty() &&
           !(scales->shape.size() == 2 && scales->shape[0] == entry.shape[0] &&
             scales->shape[1] == 1)) ||
          !marker || marker->dtype != Dtype::kU8 || marker->shape.size() != 1 ||
          marker->begin == marker->end ||
          (quant_layers && !quant_layers->find(layer)))
        throw std::runtime_error("invalid Krea 2 INT8 layout for " + entry.name);
      try {
        weight.convrot = read_rotation(json::parse(std::string_view(
            payload + marker->begin, marker->end - marker->begin)), entry.name);
        if (quant_layers && weight.convrot !=
                                read_rotation(*quant_layers->find(layer), entry.name))
          throw std::runtime_error("conflicting rotation metadata");
      } catch (const std::exception& error) {
        throw std::runtime_error(entry.name + ": " + error.what());
      }
      if (weight.convrot && entry.shape[1] % 256 != 0)
        throw std::runtime_error("invalid Krea 2 ConvRot group size for " + entry.name);
      weight.int8_scales = payload + scales->begin;
      weight.scalar_int8_scale = scales->shape.empty();
      if (weight.scalar_int8_scale) {
        float scale;
        std::memcpy(&scale, weight.int8_scales, sizeof(scale));
        if (!std::isfinite(scale) || scale <= 0)
          throw std::runtime_error("invalid INT8 weight scale for " + entry.name);
      }
    }
    if (fp8) {
      const auto layer = entry.name.substr(0, entry.name.size() - 7);
      const auto* marker = lookup(layer + ".comfy_quant");
      const auto* scales = lookup(layer + ".weight_scale");
      if (entry.shape.size() != 2 || !scales || scales->dtype != Dtype::kF32 ||
          !scales->shape.empty() || !marker || marker->dtype != Dtype::kU8 ||
          marker->shape.size() != 1 || marker->begin == marker->end)
        throw std::runtime_error("invalid scaled Qwen FP8 tensor " + entry.name);
      try {
        if (json::parse(std::string_view(payload + marker->begin,
                                        marker->end - marker->begin))
                .member_str("format") != "float8_e4m3fn")
          throw std::runtime_error("expected float8_e4m3fn");
      } catch (const std::exception& error) {
        throw std::runtime_error(entry.name + ": " + error.what());
      }
      float scale;
      std::memcpy(&scale, payload + scales->begin, sizeof(scale));
      if (!std::isfinite(scale) || scale <= 0)
        throw std::runtime_error("invalid FP8 weight scale for " + entry.name);
      weight.fp8_scale = payload + scales->begin;
    }
    for (const auto dim : entry.shape)
      weight.shape.push_back(static_cast<int>(dim));
    // ComfyUI stores block scale_shift_table (`mod.lin`) as flat [36864].
    if (remap_comfy_dit && weight.shape.size() == 1) {
      if (name.ends_with(".scale_shift_table") && weight.shape[0] == 36864)
        weight.shape = {6, 6144};
      else if (name == "final_layer.scale_shift_table" &&
               weight.shape[0] == 12288)
        weight.shape = {2, 6144};
    }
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
