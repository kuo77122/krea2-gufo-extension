#ifndef GUFO_MODELS_KREA2_SAMPLER_HPP_
#define GUFO_MODELS_KREA2_SAMPLER_HPP_

#include <span>
#include <string_view>
#include <vector>

namespace gufo::models::krea2 {

enum class Sampler { kEuler, kErSde };
enum class SigmaSchedule { kDefault, kBeta };

struct SamplingOptions {
  Sampler sampler{Sampler::kEuler};
  SigmaSchedule schedule{SigmaSchedule::kDefault};
};

SamplingOptions ParseSamplingOptions(std::string_view sampler,
                                     std::string_view schedule);
std::vector<float> BetaSigmas(int steps);
void OffsetErSdeFirstSigma(std::span<float> sigmas);

struct ErSdeStep {
  float sigma;
  // Stage 0 returns the denoised prediction at the end of the schedule.
  int stage;
  float latent{}, denoised{}, inv_dt{}, first{}, second{}, noise{};
};

ErSdeStep ErSdeCoefficients(std::span<const float> sigmas, int step);

}  // namespace gufo::models::krea2

#endif
