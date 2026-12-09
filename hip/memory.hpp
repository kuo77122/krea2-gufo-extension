#ifndef GUFO_MODELS_KREA2_HIP_MEMORY_HPP_
#define GUFO_MODELS_KREA2_HIP_MEMORY_HPP_

#include <cstdint>
#include <string>

namespace gufo::models::krea2::hip {

struct DeviceMemory {
  bool hip_valid{false};
  std::uint64_t hip_free{0};
  std::uint64_t hip_total{0};
  std::uint64_t host_available{0};

  std::uint64_t Available(std::uint64_t host_reserve) const;
  std::string Describe() const;
};

DeviceMemory QueryDeviceMemory();

}  // namespace gufo::models::krea2::hip

#endif
