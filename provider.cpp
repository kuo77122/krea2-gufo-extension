#include <gufo/ext/generated/krea2_constants.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/registry.hpp>
#include <stdexcept>
#include <string>

#include "model.hpp"
#include "probe.hpp"

namespace gufo::models::krea2 {

#if defined(ENGINE_ENABLE_HIP)
class Krea2RunnerImpl : public ext::ImageRunner {
public:
  explicit Krea2RunnerImpl(std::unique_ptr<Model> model)
      : model_(std::move(model)) {}

  ext::ImageResult Generate(
      const ext::ImageRequest& request,
      const ext::CancellationCheck& is_cancelled) override {
    return model_->Generate(request, is_cancelled);
  }

  std::optional<ext::ImageCapabilities> Capabilities() const override {
    return kCapabilities;
  }

  void ValidateRequest(const ext::ImageRequest& request) const override {
    krea2::ValidateRequest(request);
  }

  ext::ImageLoraInfo AddLora(const std::string& name,
                             const std::string& path) override {
    return model_->AddLora(name, path);
  }

  std::vector<ext::ImageLora> ActiveLoras() const override {
    return model_->ActiveLoras();
  }

  bool DeviceLost() const override { return model_->DeviceLost(); }

private:
  std::unique_ptr<Model> model_;
};

ModelOptions ParseOptions(const ext::ParsedOptions& options) {
  ModelOptions result;
  if (const auto it = options.find("--krea2-quant"); it != options.end()) {
    if (const auto* q = std::get_if<std::string>(&it->second);
        q && !q->empty()) {
      if (*q == "bf16") {
        result.quant = QuantMode::kBf16;
      } else if (*q == "int8") {
        result.quant = QuantMode::kInt8;
      } else {
        throw std::invalid_argument("unsupported --krea2-quant value: " + *q +
                                    " (expected bf16 or int8)");
      }
    }
  }
  if (const auto it = options.find("--krea2-transformer");
      it != options.end()) {
    if (const auto* p = std::get_if<std::string>(&it->second);
        p && !p->empty()) {
      result.transformer_override = *p;
    }
  }
  const auto value = [&](const char* key, std::string_view fallback) {
    const auto it = options.find(key);
    return it == options.end() ? fallback :
           std::string_view(std::get<std::string>(it->second));
  };
  result.sampling = ParseSamplingOptions(value("--krea2-sampler", "euler"),
                                         value("--krea2-scheduler", "default"));
  return result;
}

std::unique_ptr<ext::ImageRunner> CreateKrea2Runner(
    const std::string& model_root, std::string* error) {
  try {
    auto model = std::make_unique<Model>(model_root);
    return std::make_unique<Krea2RunnerImpl>(std::move(model));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}

std::unique_ptr<ext::ImageRunner> CreateKrea2RunnerWithOptions(
    const ext::ImageRunnerOptions& options, std::string* error) {
  try {
    auto model = std::make_unique<Model>(options.model_root,
                                         ParseOptions(options.options));
    return std::make_unique<Krea2RunnerImpl>(std::move(model));
  } catch (const std::exception& e) {
    if (error)
      *error = e.what();
    return nullptr;
  }
}
#endif

}  // namespace gufo::models::krea2

void krea2_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(gufo::ext::generated::extension_krea2::kProvider_krea2);
#if defined(ENGINE_ENABLE_HIP)
  using namespace gufo::models::krea2;
  registry.AddImageProvider({
      .id = "krea2",
      .probe = &ProbeKrea2,
      .resolve = &ResolveKrea2Artifacts,
      .create = &CreateKrea2Runner,
      .create_with_options = &CreateKrea2RunnerWithOptions,
  });
#endif
}
