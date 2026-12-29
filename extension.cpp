#include <filesystem>
#include <gufo/ext/generated/krea2_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>
#include <string>
#include <string_view>

#include "probe.hpp"
#include "weights.hpp"

namespace gufo::models::krea2 {

bool ProbeKrea2(std::string_view model_root) {
  try {
    const auto root = std::filesystem::path(model_root);
    if (std::filesystem::is_regular_file(root / "krea2_comfyui.json"))
      return true;
    const auto path = root / "model_index.json";
    if (!std::filesystem::exists(path)) {
      return false;
    }
    const auto index = ReadJson(path);
    return index.member_str("_class_name") == "Krea2Pipeline";
  } catch (...) {
    return false;
  }
}

bool ResolveKrea2Artifacts(std::string_view model_root, std::string* error) {
  try {
    const auto root = std::filesystem::path(model_root);
    if (std::filesystem::is_regular_file(root / "krea2_comfyui.json"))
      return true;
    const auto index = ReadJson(root / "model_index.json");
    if (index.member_str("_class_name") != "Krea2Pipeline") {
      if (error != nullptr) {
        *error = "not a Krea2Pipeline in " + root.string();
      }
      return false;
    }
    return true;
  } catch (const std::exception& e) {
    if (error != nullptr) {
      *error = e.what();
    }
    return false;
  }
}

}  // namespace gufo::models::krea2

void krea2_register(gufo::ext::Registry& registry) {
#if !defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::krea2;
  registry.AddProvider(gufo::ext::generated::extension_krea2::kProvider_krea2);
  registry.AddImageProvider({
      .id = "krea2",
      .probe = &ProbeKrea2,
      .resolve = &ResolveKrea2Artifacts,
      .create = nullptr,
      .create_with_options = nullptr,
  });
#else
  (void)registry;
#endif
}
