#pragma once

// CUDA helpers on top of the LibTorch stable ABI. One binary serves every
// PyTorch release from TORCH_TARGET_VERSION on, whatever CUDA it ships with.

#include <cuda_runtime.h>

#include <torch/csrc/inductor/aoti_torch/c/shim.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

#include <array>
#include <mutex>

namespace orbitquant::cuda {

// Makes the tensor's device current and restores the previous one.
class DeviceGuard {
 public:
  explicit DeviceGuard(torch::stable::Tensor const &tensor) {
    TORCH_ERROR_CODE_CHECK(aoti_torch_create_cuda_guard(tensor.get_device_index(), &guard_));
  }
  ~DeviceGuard() {
    aoti_torch_delete_cuda_guard(guard_);
  }
  DeviceGuard(DeviceGuard const &) = delete;
  DeviceGuard &operator=(DeviceGuard const &) = delete;

 private:
  CUDAGuardHandle guard_ = nullptr;
};

inline int32_t current_device() {
  int32_t device = 0;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_device_index(&device));
  return device;
}

inline cudaStream_t current_stream() {
  void *stream = nullptr;
  TORCH_ERROR_CODE_CHECK(aoti_torch_get_current_cuda_stream(current_device(), &stream));
  return static_cast<cudaStream_t>(stream);
}

inline cudaDeviceProp const *current_device_properties() {
  constexpr int32_t max_devices = 128;
  static std::array<cudaDeviceProp, max_devices> properties;
  static std::array<std::once_flag, max_devices> loaded;
  const int32_t device = current_device();
  STD_TORCH_CHECK(device >= 0 && device < max_devices, "unexpected CUDA device index");
  std::call_once(loaded[device], [device] {
    STD_CUDA_CHECK(cudaGetDeviceProperties(&properties[device], device));
  });
  return &properties[device];
}

// Calls `function` with a value of the C++ type behind `dtype`.
template <typename Function>
void dispatch_floating_type(torch::headeronly::ScalarType dtype, Function &&function) {
  using torch::headeronly::ScalarType;
  switch (dtype) {
    case ScalarType::Float:
      return function(float{});
    case ScalarType::Double:
      return function(double{});
    case ScalarType::Half:
      return function(c10::Half{});
    case ScalarType::BFloat16:
      return function(c10::BFloat16{});
    default:
      STD_TORCH_CHECK(false, "expected a floating point tensor");
  }
}

}  // namespace orbitquant::cuda
