#include "lora.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::krea2 {
namespace {

constexpr std::string_view kPrefixes[] = {
    "diffusion_model.transformer.",
    "base_model.model.transformer.",
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
};

constexpr std::string_view kBlockModules[] = {
    "attn.to_q",     "attn.to_k", "attn.to_v",   "attn.to_gate",
    "attn.to_out.0", "ff.gate",   "ff.up",       "ff.down",
    "attn.norm_q",   "attn.norm_k",
};

constexpr std::string_view kTextFusionBlockModules[] = {
    "attn.to_q", "attn.to_k", "attn.to_v", "attn.to_gate", "attn.to_out.0",
    "ff.gate",   "ff.up",     "ff.down",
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
    const auto block = "transformer_blocks." + std::to_string(b) + ".";
    for (auto module : kBlockModules)
      schema.modules.emplace(block + std::string(module),
                             whole(block + std::string(module)));
    // Support fused Civitai/Krea-2-Raw QKV / gate_up LoRA layouts as well.
    schema.modules.emplace(
        block + "attn.to_qkv",
        std::vector<lora::Slice>{
            {"transformer." + block + "attn.to_q.weight"},
            {"transformer." + block + "attn.to_k.weight"},
            {"transformer." + block + "attn.to_v.weight"}});
    schema.modules.emplace(
        block + "attn.to_qkv_gate",
        std::vector<lora::Slice>{
            {"transformer." + block + "attn.to_q.weight"},
            {"transformer." + block + "attn.to_k.weight"},
            {"transformer." + block + "attn.to_v.weight"},
            {"transformer." + block + "attn.to_gate.weight"}});
    schema.modules.emplace(
        block + "ff.gate_up",
        std::vector<lora::Slice>{
            {"transformer." + block + "ff.gate.weight"},
            {"transformer." + block + "ff.up.weight"}});
  }
  for (int b = 0; b < 2; ++b) {
    for (std::string_view group :
         {"text_fusion.layerwise_blocks.", "text_fusion.refiner_blocks."}) {
      const auto prefix = std::string(group) + std::to_string(b) + ".";
      for (auto module : kTextFusionBlockModules)
        schema.modules.emplace(prefix + std::string(module),
                               whole(prefix + std::string(module)));
    }
  }
  for (auto module : kGlobalModules)
    schema.modules.emplace(std::string(module), whole(std::string(module)));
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
