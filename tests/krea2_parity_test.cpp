#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "model.hpp"

int main(int argc, char** argv) {
  std::filesystem::path model_root = "/home/arnomatic/models/Krea-2-Turbo";
  std::string prompt =
      "A candid street photograph of an old vintage denim jacket hanging on a "
      "weathered wooden chair in warm afternoon sunlight, 35mm film grain";
  int width = 1024;
  int height = 1024;
  int steps = 8;
  std::uint64_t seed = 42;
  std::string out_png;
  std::string noise_bin;
  std::string dump_dir;
  int runs = 1;
  std::string lora_path;
  float lora_scale = 1.0F;
  std::filesystem::path transformer_override;
  std::string sampler = "euler", scheduler = "default";
  gufo::models::krea2::QuantMode quant = gufo::models::krea2::QuantMode::kBf16;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--model" && i + 1 < argc)
      model_root = argv[++i];
    else if (arg == "--prompt" && i + 1 < argc)
      prompt = argv[++i];
    else if (arg == "--width" && i + 1 < argc)
      width = std::stoi(argv[++i]);
    else if (arg == "--height" && i + 1 < argc)
      height = std::stoi(argv[++i]);
    else if (arg == "--steps" && i + 1 < argc)
      steps = std::stoi(argv[++i]);
    else if (arg == "--seed" && i + 1 < argc)
      seed = std::stoull(argv[++i]);
    else if (arg == "--out" && i + 1 < argc)
      out_png = argv[++i];
    else if (arg == "--noise-bin" && i + 1 < argc)
      noise_bin = argv[++i];
    else if (arg == "--dump-dir" && i + 1 < argc)
      dump_dir = argv[++i];
    else if (arg == "--runs" && i + 1 < argc)
      runs = std::stoi(argv[++i]);
    else if (arg == "--int8")
      quant = gufo::models::krea2::QuantMode::kInt8;
    else if (arg == "--lora" && i + 1 < argc)
      lora_path = argv[++i];
    else if (arg == "--lora-scale" && i + 1 < argc)
      lora_scale = std::stof(argv[++i]);
    else if (arg == "--transformer" && i + 1 < argc)
      transformer_override = argv[++i];
    else if (arg == "--sampler" && i + 1 < argc)
      sampler = argv[++i];
    else if (arg == "--scheduler" && i + 1 < argc)
      scheduler = argv[++i];
    else {
      std::cerr << "unknown argument or missing value: " << arg << '\n';
      return 2;
    }
  }

  if (!std::filesystem::exists(model_root / "model_index.json") &&
      !std::filesystem::exists(model_root / "krea2_comfyui.json")) {
    std::cout << "Skipping krea2_parity_test: model not found at " << model_root
              << "\n";
    return 77;
  }

  try {
    const auto sampling = gufo::models::krea2::ParseSamplingOptions(sampler, scheduler);
    gufo::models::krea2::Model model(
        model_root,
        {.quant = quant, .transformer_override = transformer_override});

    // Quick tokenizer sanity check.
    const auto ids = model.Tokenize(prompt);
    std::cout << "Tokenized prompt (" << ids.size() << " tokens):";
    for (std::size_t i = 0; i < std::min<std::size_t>(ids.size(), 16); ++i)
      std::cout << " " << ids[i];
    std::cout << "\n";

    std::vector<float> ext_noise;
    if (!noise_bin.empty()) {
      std::ifstream in(noise_bin, std::ios::binary | std::ios::ate);
      if (!in)
        throw std::runtime_error("cannot open noise bin: " + noise_bin);
      const auto bytes = static_cast<std::size_t>(in.tellg());
      in.seekg(0);
      ext_noise.resize(bytes / sizeof(float));
      in.read(reinterpret_cast<char*>(ext_noise.data()), bytes);
    }

    gufo::models::krea2::Observer observer;
    if (!dump_dir.empty()) {
      std::filesystem::create_directories(dump_dir);
      observer.write = [&](std::string_view name, std::span<const float> vals,
                           int rows, int cols) {
        std::filesystem::path p =
            std::filesystem::path(dump_dir) / (std::string(name) + ".bin");
        std::ofstream f(p, std::ios::binary);
        std::int32_t hdr[2] = {rows, cols};
        f.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        f.write(reinterpret_cast<const char*>(vals.data()),
                vals.size() * sizeof(float));
        double sum = 0, sq = 0;
        for (float v : vals) {
          sum += v;
          sq += static_cast<double>(v) * v;
        }
        std::cout << "  [obs] " << name << " [" << rows << "x" << cols
                  << "] mean=" << (sum / vals.size())
                  << " rms=" << std::sqrt(sq / vals.size()) << "\n";
      };
    }

    gufo::models::krea2::Request req;
    req.prompt = prompt;
    req.width = width;
    req.height = height;
    req.steps = steps;
    req.seed = seed;
    if (!lora_path.empty()) {
      const auto info = model.AddLora("test_lora", lora_path);
      std::cout << "Loaded LoRA (" << info.format << ", " << info.targets
                << " targets, rank " << info.min_rank << ".." << info.max_rank
                << ", scale=" << lora_scale << ")\n";
      req.loras.push_back({"test_lora", lora_scale});
    }

    for (int r = 0; r < runs; ++r) {
      auto res = model.Generate(req, {}, r == 0 ? observer : gufo::models::krea2::Observer{},
                                ext_noise, sampling);
      std::cout << "Run " << (r + 1) << "/" << runs << ": "
                << "prompt_ms=" << res.metrics.prompt_ms
                << " denoise_ms=" << res.metrics.denoise_ms
                << " vae_ms=" << res.metrics.vae_ms
                << " total_ms=" << res.metrics.total_ms
                << " weights_mib=" << (res.metrics.resident_weight_bytes >> 20)
                << "\n";
      if (!out_png.empty() && r == runs - 1) {
        const auto png = gufo::models::krea2::EncodePng(res.image);
        std::ofstream f(out_png, std::ios::binary);
        f.write(reinterpret_cast<const char*>(png.data()), png.size());
        std::cout << "Saved " << out_png << " (" << png.size() << " bytes)\n";
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
