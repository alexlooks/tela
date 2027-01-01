#include "models/magi2/kernels/dwd.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
namespace d = tela::models::magi2::dwd;

void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

template <class T>
struct Buffer {
  T* ptr = nullptr;
  explicit Buffer(int n) {
    check(cudaMallocManaged(&ptr, n * sizeof(T)));
    std::fill_n(ptr, n, T{});
  }
  ~Buffer() { cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};
}

int main() try {
  constexpr int bytes = 32 * 48 * 3;
  Buffer<float> features(18 * 64), weight(4 * 64 * 768), bias(4 * 768);
  Buffer<std::uint8_t> rgb(bytes);
  Buffer<int> invalid(1);
  for (int i = 0; i < 18; ++i) features.ptr[64 * i + 7] = (i - 9) / 16.f;
  for (int p = 0; p < 4; ++p) {
    for (int i = 0; i < 768; ++i) {
      weight.ptr[(p * 64 + 7) * 768 + i] = 1.f;
      bias.ptr[p * 768 + i] = (i % 3 - 1) * 0.75f + p * 0.125f;
    }
  }
  auto launch = [&](int frame) {
    return d::render_frame(features.ptr, weight.ptr, bias.ptr, frame, 3, 2, 3, rgb.ptr, invalid.ptr, nullptr);
  };
  if (launch(9) != cudaErrorInvalidValue) throw std::runtime_error("DWD accepted invalid frame");
  for (int frame = 0; frame < 9; ++frame) {
    check(launch(frame));
    check(cudaDeviceSynchronize());
    if (*invalid.ptr) throw std::runtime_error("DWD unexpected nonfinite");
    for (int i = 0; i < bytes; ++i) {
      const int tile = (frame + 3) / 4 * 6 + i / (16 * 48 * 3) * 3 + (i / 3 % 48) / 16;
      const int phase = frame == 0 ? 0 : (frame + 3) % 4;
      const float v = (tile - 9) / 16.f + (i % 3 - 1) * 0.75f + phase * 0.125f;
      const int expected = static_cast<int>((std::clamp(v, -1.f, 1.f) + 1.f) * 127.5f + 0.5f);
      if (rgb.ptr[i] != expected) throw std::runtime_error("DWD pixel mismatch");
    }
  }
  features.ptr[7] = std::numeric_limits<float>::quiet_NaN();
  check(launch(0));
  check(cudaDeviceSynchronize());
  if (!*invalid.ptr) throw std::runtime_error("DWD missed nonfinite");
  std::cout << "DWD 9-frame CUDA parity OK\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
