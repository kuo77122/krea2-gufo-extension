#include "lora.hpp"

#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::krea2 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "base_model.model.diffusion_model.",
    "base_model.model.transformer.",
    "diffusion_model.transformer.",
    "model.diffusion_model.",
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
};

constexpr std::string_view kBlockModules[] = {
    "attn.to_q",     "attn.to_k", "attn.to_v",   "attn.to_gate",
    "attn.to_out.0", "ff.gate",   "ff.up",       "ff.down",
    "attn.norm_q",   "attn.norm_k",
};

constexpr std::pair<std::string_view, std::string_view> kComfyBlockModules[] = {
    {"attn.wq", "attn.to_q"},
    {"attn.wk", "attn.to_k"},
    {"attn.wv", "attn.to_v"},
    {"attn.wo", "attn.to_out.0"},
    {"attn.gate", "attn.to_gate"},
    {"attn.qknorm.qnorm", "attn.norm_q"},
    {"attn.qknorm.knorm", "attn.norm_k"},
    {"mlp.gate", "ff.gate"},
    {"mlp.up", "ff.up"},
    {"mlp.down", "ff.down"},
};

constexpr std::string_view kTextFusionBlockModules[] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate", "attn.to_out.0",
    "ff.gate",   "ff.up",     "ff.down",
};

constexpr std::pair<std::string_view, std::string_view>
    kComfyTextFusionBlockModules[] = {
        {"attn.wq", "attn.to_q"},
        {"attn.wk", "attn.to_k"},
        {"attn.wv", "attn.to_v"},
        {"attn.wo", "attn.to_out.0"},
        {"attn.gate", "attn.to_gate"},
        {"mlp.gate", "ff.gate"},
        {"mlp.up", "ff.up"},
        {"mlp.down", "ff.down"},
    };

constexpr std::string_view kGlobalModules[] = {
    "img_in",
    "txt_in.linear_1",
    "txt_in.linear_2",
    "time_embed.linear_1",
    "time_embed.linear_2",
    "time_mod_proj",
    "text_fusion.projector",
    "final_layer.linear",
};

constexpr std::pair<std::string_view, std::string_view> kComfyGlobalModules[] =
    {
        {"first", "img_in"},
        {"txtmlp.1", "txt_in.linear_1"},
        {"txtmlp.3", "txt_in.linear_2"},
        {"tmlp.0", "time_embed.linear_1"},
        {"tmlp.2", "time_embed.linear_2"},
        {"tproj.1", "time_mod_proj"},
        {"txtfusion.projector", "text_fusion.projector"},
        {"last.linear", "final_layer.linear"},
    };

lora::Schema Schema(const LoraAdapter::BaseShape& base) {
  lora::Schema schema;
  schema.base = base;
  schema.prefixes.assign(std::begin(kPrefixes), std::end(kPrefixes));
  const auto whole = [](const std::string& module) {
    return std::vector<lora::Slice>{{"transformer." + module + ".weight"}};
  };
  int blocks = 0;
  while (!base("transformer.transformer_blocks." + std::to_string(blocks) +
               ".attn.to_q.weight")
              .empty())
    ++blocks;
  for (int b = 0; b < blocks; ++b) {
    const auto idx = std::to_string(b) + ".";
    const auto block = "transformer_blocks." + idx;
    const auto comfy_block = "blocks." + idx;
    for (auto module : kBlockModules)
      schema.modules.emplace(block + std::string(module),
                             whole(block + std::string(module)));
    for (const auto& [comfy_mod, diff_mod] : kComfyBlockModules)
      schema.modules.emplace(comfy_block + std::string(comfy_mod),
                             whole(block + std::string(diff_mod)));
    // Support fused ComfyUI/Diffusers QKV / gate_up LoRA layouts.
    const std::vector<lora::Slice> qkv_slices = {
        {"transformer." + block + "attn.to_q.weight"},
        {"transformer." + block + "attn.to_k.weight"},
        {"transformer." + block + "attn.to_v.weight"}};
    const std::vector<lora::Slice> qkv_gate_slices = {
        {"transformer." + block + "attn.to_q.weight"},
        {"transformer." + block + "attn.to_k.weight"},
        {"transformer." + block + "attn.to_v.weight"},
        {"transformer." + block + "attn.to_gate.weight"}};
    const std::vector<lora::Slice> gate_up_slices = {
        {"transformer." + block + "ff.gate.weight"},
        {"transformer." + block + "ff.up.weight"}};
    schema.modules.emplace(block + "attn.to_qkv", qkv_slices);
    schema.modules.emplace(comfy_block + "attn.qkv", qkv_slices);
    schema.modules.emplace(block + "attn.to_qkv_gate", qkv_gate_slices);
    schema.modules.emplace(comfy_block + "attn.qkv_gate", qkv_gate_slices);
    schema.modules.emplace(block + "ff.gate_up", gate_up_slices);
    schema.modules.emplace(comfy_block + "mlp.gate_up", gate_up_slices);
  }
  for (int b = 0; b < 2; ++b) {
    const auto idx = std::to_string(b) + ".";
    for (const auto& [diff_group, comfy_group] :
         {std::pair{"text_fusion.layerwise_blocks.",
                    "txtfusion.layerwise_blocks."},
          std::pair{"text_fusion.refiner_blocks.",
                    "txtfusion.refiner_blocks."}}) {
      const auto diff_prefix = std::string(diff_group) + idx;
      const auto comfy_prefix = std::string(comfy_group) + idx;
      for (auto module : kTextFusionBlockModules)
        schema.modules.emplace(diff_prefix + std::string(module),
                               whole(diff_prefix + std::string(module)));
      for (const auto& [comfy_mod, diff_mod] : kComfyTextFusionBlockModules)
        schema.modules.emplace(comfy_prefix + std::string(comfy_mod),
                               whole(diff_prefix + std::string(diff_mod)));
    }
  }
  for (auto module : kGlobalModules)
    schema.modules.emplace(std::string(module), whole(std::string(module)));
  for (const auto& [comfy_mod, diff_mod] : kComfyGlobalModules)
    schema.modules.emplace(std::string(comfy_mod),
                           whole(std::string(diff_mod)));
  schema.unknown = [](std::string_view module) -> std::string {
    if (module.starts_with("lora_unet_") || module.starts_with("lora_te"))
      return {};
    return "not a Krea 2 transformer module";
  };
  return schema;
}

}  // namespace

LoraAdapter::LoraAdapter(const std::filesystem::path& path,
                         const BaseShape& base)
    : lora::Adapter(path, Schema(base)) {}

}  // namespace gufo::models::krea2
