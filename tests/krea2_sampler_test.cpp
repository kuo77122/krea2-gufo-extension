#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

#include "hip/runtime.hpp"
#include "sampler.hpp"

namespace k2 = gufo::models::krea2;
namespace {

void Require(bool ok, const char* message) {
  if (!ok)
    throw std::runtime_error(message);
}

void Check(hipError_t status) {
  if (status != hipSuccess)
    throw std::runtime_error(hipGetErrorString(status));
}

template<class T>
struct DeviceScalar {
  T* data{};
  DeviceScalar() { Check(hipMalloc(&data, sizeof(T))); }
  ~DeviceScalar() { (void)hipFree(data); }
  DeviceScalar(const DeviceScalar&) = delete;
  DeviceScalar& operator=(const DeviceScalar&) = delete;
  void Set(T value) { Check(hipMemcpy(data, &value, sizeof(T), hipMemcpyHostToDevice)); }
  T Get() const {
    T value;
    Check(hipMemcpy(&value, data, sizeof(T), hipMemcpyDeviceToHost));
    return value;
  }
};

void TestErSde() {
  std::array sigmas{1.F, 0.75F, 0.4F, 0.15F, 0.F};
  k2::OffsetErSdeFirstSigma(sigmas);
  Require(std::abs(sigmas[0] - 0.99996835F) < 1e-7F && sigmas[1] == .75F,
          "ER SDE first-sigma offset");
  const std::array<std::uint16_t, 4> velocity{0x3fa0, 0xbf40, 0x3ec0, 0xbe80};
  const std::array noise{0.2F, -0.1F, 0.25F, 0.5F};
  // Independently integrated scalar flow SDE, rounding only the latent to BF16
  // between model evaluations. Covers stages 1, 2, 3 and the sigma=0 endpoint.
  const std::array<std::uint16_t, 4> expected{0xbbcc, 0x3e7d, 0x3df2, 0x3e1f};
  DeviceScalar<std::uint16_t> latent, v, output;
  DeviceScalar<float> eps, history, derivative;
  latent.Set(0x3f20);
  for (int i = 0; i < 4; ++i) {
    v.Set(velocity[i]);
    eps.Set(noise[i]);
    k2::hip::ErSdeUpdate(latent.data, v.data, eps.data, history.data,
                          derivative.data, output.data, 1,
                          k2::ErSdeCoefficients(sigmas, i), nullptr);
    Check(hipGetLastError());
    const auto actual = output.Get();
    Require(actual == expected[i], "ER SDE scalar update differs from reference");
    latent.Set(actual);
  }
}

}  // namespace

int main() {
  try {
    const std::array expected{1.F, .987112403F, .957517445F, .911803782F,
                              .847310960F, .759583950F, .642623246F, .491175115F,
                              .306970149F, .115485437F, 0.F};
    const auto actual = k2::BetaSigmas(10);
    Require(actual.size() == expected.size(), "wrong Beta schedule length");
    for (std::size_t i = 0; i < actual.size(); ++i)
      Require(std::abs(actual[i] - expected[i]) <= 1e-7F, "Beta sigma differs");
    Require(k2::BetaSigmas(1) == std::vector<float>{1, 0}, "one-step Beta schedule");
    const auto many = k2::BetaSigmas(100);
    Require(many.front() == 1 && many.back() == 0 &&
                std::adjacent_find(many.begin(), many.end(), std::less_equal{}) == many.end(),
            "Beta must remove repeated indices and end in zero");
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || !count)
      return 77;
    TestErSde();
    std::cout << "Beta schedule and fixed-noise ER SDE stages passed\n";
  } catch (const std::exception& err) {
    std::cerr << err.what() << '\n';
    return 1;
  }
}
