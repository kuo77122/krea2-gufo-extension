#ifndef GUFO_MODELS_KREA2_PROBE_HPP_
#define GUFO_MODELS_KREA2_PROBE_HPP_

#include <string>
#include <string_view>

namespace gufo::models::krea2 {

bool ProbeKrea2(std::string_view model_root);
bool ResolveKrea2Artifacts(std::string_view model_root, std::string* error);

}  // namespace gufo::models::krea2

#endif
