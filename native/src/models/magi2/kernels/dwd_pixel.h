#pragma once

#include <cstddef>

namespace tela::models::magi2::dwd {

inline constexpr int k_rank = 64;
inline constexpr int k_side = 16;
inline constexpr int k_stride = 4;
inline constexpr int k_patch = k_side * k_side * 3;

struct Pixel {
  std::size_t row;
  int phase;
  int channel;
};

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr Pixel locate(int frame, int tiles_h, int tiles_w, int byte) noexcept {
  const int t = frame == 0 ? 0 : 1 + (frame - 1) / k_stride;
  const int phase = frame == 0 ? 0 : (frame - 1) % k_stride;
  const int y = byte / (tiles_w * k_side * 3);
  const int x = (byte / 3) % (tiles_w * k_side);
  return {(std::size_t(t) * tiles_h + y / k_side) * tiles_w + x / k_side, phase,
          ((y % k_side) * k_side + x % k_side) * 3 + byte % 3};
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float predict(Pixel p, const float* features, const float* weight, const float* bias) noexcept {
  float value = bias[p.phase * k_patch + p.channel];
  for (int i = 0; i < k_rank; ++i) {
    value += features[p.row * k_rank + i] * weight[(p.phase * k_rank + i) * k_patch + p.channel];
  }
  return value;
}

}
