#pragma once

#include <cmath>
#include <cstdint>
#include <span>
#include <stdexcept>

namespace qtip {

inline float row_step(std::span<const float> values) {
  float peak = 1.e-20f;
  for (float x : values) peak = std::fmax(peak, std::abs(x));
  return peak / 127.f;
}

inline float e4m3fn(std::uint8_t x) {
  const int magnitude = x & 127;
  if (magnitude == 127) throw std::invalid_argument("NaN relative scale");
  const int exponent = magnitude >> 3;
  const float value = exponent == 0 ? std::ldexp(float(magnitude), -9) : std::ldexp(float(8 + (x & 7)), exponent - 10);
  return x & 128 ? -value : value;
}

inline void decode_row(std::span<const std::uint8_t> packed, std::span<const std::uint8_t> scales, float channel,
                       std::span<const float> table, std::span<float> output) {
  if (packed.empty() || packed.size() % 16 || packed.size() / 16 != scales.size() ||
      output.size() / 4 != packed.size() || output.size() % 4 || table.size() != 2048 || !std::isfinite(channel))
    throw std::invalid_argument("invalid QTIP-2 row");
  unsigned state = 0;
  std::size_t pos = 0;
  for (auto byte : packed) {
    const float scale = e4m3fn(scales[pos / 64]);
    for (int shift : {0, 4}) {
      state = ((state << 4) | ((byte >> shift) & 15u)) & 1023u;
      for (unsigned lane = 0; lane < 2; ++lane) {
        output[pos++] = table[2 * state + lane] * scale * channel;
      }
    }
  }
}

}
