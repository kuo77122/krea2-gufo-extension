#ifndef GUFO_MODELS_KREA2_TOKENIZER_HPP_
#define GUFO_MODELS_KREA2_TOKENIZER_HPP_

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace gufo::models::krea2 {

/// Standalone Qwen2 byte-level BPE tokenizer loaded from tokenizer/tokenizer.json.
class Tokenizer {
public:
  explicit Tokenizer(const std::filesystem::path& root,
                     const std::filesystem::path& comfy_tokenizer = {});
  std::vector<std::uint32_t> Encode(std::string_view input) const;

private:
  void EncodeBpePiece(std::string_view piece,
                      std::vector<std::uint32_t>& out) const;

  std::string pattern_;
  std::unordered_map<std::string, std::uint32_t> vocab_;
  std::unordered_map<std::string, std::uint32_t> merge_rank_;
  std::vector<std::pair<std::string, std::uint32_t>> specials_;
};

}  // namespace gufo::models::krea2

#endif
