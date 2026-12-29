#include "sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace gufo::models::krea2 {
namespace {

constexpr double kFluxShift = 1.15;
constexpr int kFluxTimesteps = 10000;
constexpr double kBetaShape = 0.6;

float FluxSigma(float t) {
  const float shift = static_cast<float>(std::exp(kFluxShift));
  return shift / (shift + (1.0F / t - 1.0F));
}

// Integrate the binomial series for (1-x)^(a-1) up to x <= 1/2.
// Symmetry keeps convergence fast and avoids cancellation near 1.
double BetaCdf(double x) {
  if (x == 0.5)
    return 0.5;
  if (x > 0.5)
    return 1.0 - BetaCdf(1.0 - x);
  static const double normalization =
      std::tgamma(2 * kBetaShape) / std::pow(std::tgamma(kBetaShape), 2);
  double term = 1, sum = 1 / kBetaShape;
  for (int n = 1; n <= 48; ++n) {
    term *= x * (n - kBetaShape) / n;
    sum += term / (n + kBetaShape);
  }
  return std::pow(x, kBetaShape) * sum * normalization;
}

int BetaIndex(double probability) {
  int lo = 0, hi = kFluxTimesteps - 1;
  while (lo < hi) {
    const int m = (lo + hi) / 2;
    const double boundary = BetaCdf((m + 0.5) / (kFluxTimesteps - 1));
    if (probability > boundary || (probability == boundary && m % 2 == 1))
      lo = m + 1;
    else
      hi = m;
  }
  return lo;
}

double Lambda(double sigma) { return sigma / (1.0 - sigma); }

double ScaleNoise(double lambda) {
  return lambda * (std::exp(std::pow(lambda, 0.3)) + 10.0);
}

}  // namespace

SamplingOptions ParseSamplingOptions(std::string_view sampler,
                                     std::string_view schedule) {
  SamplingOptions result;
  if (sampler == "er_sde")
    result.sampler = Sampler::kErSde;
  else if (sampler != "euler")
    throw std::invalid_argument("Krea 2 sampler must be euler or er_sde");
  if (schedule == "beta")
    result.schedule = SigmaSchedule::kBeta;
  else if (schedule != "default")
    throw std::invalid_argument("Krea 2 scheduler must be default or beta");
  return result;
}

std::vector<float> BetaSigmas(int steps) {
  if (steps < 1 || steps > 100)
    throw std::invalid_argument("Krea 2 steps must be between 1 and 100");
  std::vector<float> out;
  out.reserve(steps + 1);
  int previous = -1;
  for (int i = 0; i < steps; ++i) {
    const int index = BetaIndex(1.0 - static_cast<double>(i) / steps);
    if (index != previous)
      out.push_back(FluxSigma(float(index + 1) / kFluxTimesteps));
    previous = index;
  }
  out.push_back(0);
  return out;
}

void OffsetErSdeFirstSigma(std::span<float> sigmas) {
  if (sigmas.size() > 1 && sigmas.front() >= 1.0F)
    sigmas.front() = FluxSigma(1.0F - 1e-4F);
}

ErSdeStep ErSdeCoefficients(std::span<const float> sigmas, int i) {
  ErSdeStep step{.sigma = sigmas[i], .stage = std::min(i + 1, 3)};
  const double next = sigmas[i + 1];
  if (next == 0) {
    step.stage = 0;
    step.denoised = 1;
    return step;
  }
  const double s = Lambda(step.sigma), t = Lambda(next);
  const double alpha = 1 - next;
  const double scale_t = ScaleNoise(t);
  const double ratio = scale_t / ScaleNoise(s);
  const double dt = t - s;
  step.latent = static_cast<float>((alpha / (1.0 - step.sigma)) * ratio);
  step.denoised = static_cast<float>(alpha * (1 - ratio));
  step.noise = static_cast<float>(alpha * std::sqrt(std::max(0.0,
                                              t * t - (s * ratio) * (s * ratio))));
  if (step.stage >= 2) {
    constexpr int points = 200;
    const double h = -dt / points;
    double integral = 0, moment = 0;
    for (int j = 0; j < points; ++j) {
      const double p = t + j * h;
      const double inv = 1.0 / ScaleNoise(p);
      integral += inv;
      moment += (p - s) * inv;
    }
    step.inv_dt = static_cast<float>(1.0 / (s - Lambda(sigmas[i - 1])));
    step.first = static_cast<float>(alpha * (dt + integral * h * scale_t));
    if (step.stage >= 3)
      step.second = static_cast<float>(alpha * (dt * dt / 2 + moment * h * scale_t) *
                                      (2.0 / (s - Lambda(sigmas[i - 2]))));
  }
  return step;
}

}  // namespace gufo::models::krea2
