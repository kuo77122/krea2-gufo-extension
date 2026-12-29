#include "tokenizer.hpp"

#include <unicode/normalizer2.h>
#include <unicode/regex.h>
#include <unicode/unistr.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::krea2 {
namespace {

constexpr std::uintmax_t kMaxTokenizerBytes = 256ULL << 20U;

bool GptPrintable(std::uint32_t b) noexcept {
  return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) ||
         (b >= 174 && b <= 255);
}

void Utf8Append(std::string& out, std::uint32_t cp) {
  if (cp <= 0x7f) {
    out.push_back(static_cast<char>(cp));
  } else if (cp <= 0x7ff) {
    out.push_back(static_cast<char>(0xc0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  } else {
    out.push_back(static_cast<char>(0xe0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3f)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3f)));
  }
}

const std::array<std::string, 256>& ByteToGpt2Utf8() {
  static const auto kTable = [] {
    std::array<std::string, 256> t;
    std::uint32_t n = 0;
    for (std::uint32_t x = 0; x < 256; ++x) {
      const std::uint32_t cp = GptPrintable(x) ? x : (256 + n++);
      Utf8Append(t[x], cp);
    }
    return t;
  }();
  return kTable;
}

std::string ReadFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("cannot open " + path.string());
  const auto size = in.tellg();
  if (size <= 0 || static_cast<std::uintmax_t>(size) > kMaxTokenizerBytes)
    throw std::runtime_error("invalid size for " + path.string());
  in.seekg(0);
  std::string out(static_cast<std::size_t>(size), '\0');
  if (!in.read(out.data(), size))
    throw std::runtime_error("cannot read " + path.string());
  return out;
}

}  // namespace

Tokenizer::Tokenizer(const std::filesystem::path& root,
                     const std::filesystem::path& comfy_tokenizer) {
  auto path = root / "tokenizer/tokenizer.json";
  if (!std::filesystem::exists(path))
    path = root / "processor/tokenizer.json";
  if (!comfy_tokenizer.empty())
    path = std::filesystem::is_directory(comfy_tokenizer)
               ? comfy_tokenizer / "tokenizer.json" : comfy_tokenizer;
  const bool split_files = !comfy_tokenizer.empty() &&
                           std::filesystem::is_directory(comfy_tokenizer) &&
                           !std::filesystem::exists(path);
  const auto parsed = split_files ? json::Value{} : json::parse(ReadFile(path));

  // Extract pre-tokenizer regex pattern.
  if (const auto* pre = parsed.find("pre_tokenizer")) {
    if (const auto* list = pre->find("pretokenizers"); list && list->is_array()) {
      for (const auto& item : list->items()) {
        if (item.member_str("type") == "Split") {
          if (const auto* pat = item.find("pattern")) {
            pattern_ = pat->member_str("Regex");
          }
        }
      }
    }
  }
  if (pattern_.empty()) {
    pattern_ =
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| "
        "?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
  }

  // Vocabulary.
  const auto split_vocab = split_files
                               ? json::parse(ReadFile(comfy_tokenizer / "vocab.json"))
                               : json::Value{};
  const auto* model = parsed.find("model");
  const auto* vocab = split_files ? &split_vocab
                                 : (model ? model->find("vocab") : nullptr);
  if (!vocab || !vocab->is_object())
    throw std::runtime_error("missing vocab in tokenizer.json");
  vocab_.reserve(vocab->members().size() + 64);
  for (const auto& [tok, id_val] : vocab->members()) {
    vocab_.emplace(tok, static_cast<std::uint32_t>(id_val.as_double()));
  }

  // Added / special tokens.
  if (const auto* added = parsed.find("added_tokens");
      added && added->is_array()) {
    for (const auto& item : added->items()) {
      const auto content = item.member_str("content");
      const auto* id_val = item.find("id");
      if (content.empty() || !id_val || !id_val->is_number())
        continue;
      const auto id = static_cast<std::uint32_t>(id_val->as_double());
      vocab_[content] = id;
      specials_.emplace_back(content, id);
    }
  }
  if (split_files) {
    const auto config =
        json::parse(ReadFile(comfy_tokenizer / "tokenizer_config.json"));
    const auto* decoder = config.find("added_tokens_decoder");
    if (!decoder || !decoder->is_object())
      throw std::runtime_error("missing added_tokens_decoder in tokenizer_config.json");
    for (const auto& [key, token] : decoder->members()) {
      std::uint32_t id{};
      const auto* end = key.data() + key.size();
      const auto result = std::from_chars(key.data(), end, id);
      auto content = token.member_str("content");
      if (result.ec != std::errc{} || result.ptr != end || content.empty())
        throw std::runtime_error("invalid added token in tokenizer_config.json");
      vocab_[content] = id;
      specials_.emplace_back(std::move(content), id);
    }
  }
  std::sort(specials_.begin(), specials_.end(),
            [](const auto& a, const auto& b) {
              return a.first.size() > b.first.size();
            });

  // BPE merges (supports both ["a", "b"] arrays and "a b" strings).
  if (split_files) {
    const auto contents = ReadFile(comfy_tokenizer / "merges.txt");
    std::string_view lines = contents;
    std::uint32_t rank = 0;
    while (!lines.empty()) {
      const auto end = lines.find('\n');
      auto line = lines.substr(0, end);
      if (line.ends_with('\r'))
        line.remove_suffix(1);
      if (!line.empty() && !line.starts_with("#version:"))
        merge_rank_.emplace(line, rank++);
      lines.remove_prefix(end == lines.npos ? lines.size() : end + 1);
    }
    return;
  }
  const auto* merges = model->find("merges");
  if (!merges || !merges->is_array())
    throw std::runtime_error("missing merges in tokenizer.json");
  merge_rank_.reserve(merges->size());
  std::uint32_t rank = 0;
  for (const auto& entry : merges->items()) {
    if (entry.is_array() && entry.size() == 2) {
      std::string key;
      key.reserve(entry.items()[0].str().size() + 1 +
                  entry.items()[1].str().size());
      key.append(entry.items()[0].str());
      key.push_back(' ');
      key.append(entry.items()[1].str());
      merge_rank_.emplace(std::move(key), rank++);
    } else if (entry.is_string()) {
      merge_rank_.emplace(entry.str(), rank++);
    }
  }
}

void Tokenizer::EncodeBpePiece(std::string_view piece,
                               std::vector<std::uint32_t>& out) const {
  if (piece.empty())
    return;
  const auto& table = ByteToGpt2Utf8();
  std::vector<std::string> symbols;
  symbols.reserve(piece.size());
  for (unsigned char b : piece)
    symbols.push_back(table[b]);

  // Fast path: whole encoded word is already in vocabulary.
  if (symbols.size() > 1) {
    std::string whole;
    for (const auto& s : symbols)
      whole.append(s);
    if (const auto it = vocab_.find(whole); it != vocab_.end()) {
      out.push_back(it->second);
      return;
    }
  }

  std::string pair_key;
  while (symbols.size() > 1) {
    std::uint32_t best_rank = std::numeric_limits<std::uint32_t>::max();
    std::size_t best_idx = symbols.size();
    for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
      pair_key.clear();
      pair_key.append(symbols[i]);
      pair_key.push_back(' ');
      pair_key.append(symbols[i + 1]);
      if (const auto it = merge_rank_.find(pair_key);
          it != merge_rank_.end() && it->second < best_rank) {
        best_rank = it->second;
        best_idx = i;
      }
    }
    if (best_idx == symbols.size())
      break;
    const std::string left = symbols[best_idx];
    const std::string right = symbols[best_idx + 1];
    std::vector<std::string> next;
    next.reserve(symbols.size());
    for (std::size_t i = 0; i < symbols.size();) {
      if (i + 1 < symbols.size() && symbols[i] == left &&
          symbols[i + 1] == right) {
        next.push_back(left + right);
        i += 2;
      } else {
        next.push_back(std::move(symbols[i]));
        ++i;
      }
    }
    symbols = std::move(next);
  }

  for (const auto& sym : symbols) {
    const auto it = vocab_.find(sym);
    if (it == vocab_.end())
      throw std::runtime_error("Krea 2 tokenizer missing BPE symbol: " + sym);
    out.push_back(it->second);
  }
}

std::vector<std::uint32_t> Tokenizer::Encode(std::string_view input) const {
  std::vector<std::uint32_t> result;
  UErrorCode status = U_ZERO_ERROR;
  const auto pattern =
      std::unique_ptr<icu::RegexPattern>(icu::RegexPattern::compile(
          icu::UnicodeString::fromUTF8(pattern_), 0, status));
  if (U_FAILURE(status) || !pattern)
    throw std::runtime_error("invalid Krea 2 tokenizer regex");
  const auto* normalizer = icu::Normalizer2::getNFCInstance(status);
  if (U_FAILURE(status) || !normalizer)
    throw std::runtime_error("ICU NFC normalizer initialization failed");

  while (!input.empty()) {
    std::size_t end = input.size(), length = 0;
    std::uint32_t token = 0;
    for (const auto& [special, id] : specials_) {
      const auto offset = input.find(special);
      if (offset < end || (offset == end && special.size() > length)) {
        end = offset;
        length = special.size();
        token = id;
      }
    }
    if (end > 0) {
      const auto original = icu::UnicodeString::fromUTF8(
          icu::StringPiece(input.data(), static_cast<int>(end)));
      icu::UnicodeString text;
      status = U_ZERO_ERROR;
      normalizer->normalize(original, text, status);
      if (U_FAILURE(status))
        throw std::runtime_error("NFC normalization failed");
      const auto matcher =
          std::unique_ptr<icu::RegexMatcher>(pattern->matcher(text, status));
      if (U_FAILURE(status) || !matcher)
        throw std::runtime_error("Krea 2 regex matcher failed");
      int consumed = 0;
      while (matcher->find(status)) {
        if (matcher->start(status) != consumed)
          throw std::runtime_error("Krea 2 tokenizer left unmatched text");
        std::string piece;
        matcher->group(status).toUTF8String(piece);
        EncodeBpePiece(piece, result);
        consumed = matcher->end(status);
      }
      if (U_FAILURE(status) || consumed != text.length())
        throw std::runtime_error("Krea 2 tokenization failed");
    }
    if (!length)
      break;
    result.push_back(token);
    input.remove_prefix(end + length);
  }
  return result;
}

}  // namespace gufo::models::krea2
