#pragma once

#include "core/safetensors.h"
#include "models/magi2/kernels/dwd_pixel.h"
#include "models/magi2/schedule.h"

namespace tela::models::magi2 {

inline Schedule piflow_schedule(int steps, float video_shift, float audio_shift) {
  if (steps != 2 && steps != 4) throw std::invalid_argument("magi2 piflow requires 2 or 4 steps");
  std::vector<float> knots(steps + 1);
  for (int i = 0; i < steps; ++i) knots[i] = 1.f - static_cast<float>(i) / (steps - 0.5f);
  return build_schedule(steps, knots, video_shift, audio_shift);
}

inline void require_distilled_format(const Safetensors& st, std::string_view key, int steps) {
  const auto it = st.metadata().find(std::string(key));
  const auto format = "v1-" + std::to_string(steps);
  if (it == st.metadata().end() || it->second != format) {
    throw std::runtime_error("magi2: expected dedicated adapter with " + std::string(key) + "=" + format);
  }
}

namespace dwd {

static_assert(k_stride == k_vae_temporal_stride && k_side == k_vae_spatial_stride);

struct Head {
  std::vector<float> projection, weight, bias;

  static Head load(const std::filesystem::path& path, int hidden, int steps) {
    const Safetensors st(path);
    require_distilled_format(st, "tela_magi2_dwd", steps);
    const auto read = [&](std::string_view key, std::initializer_list<std::int64_t> dims) {
      const auto& tensor = expect_tensor(st, key, Dtype::f32, dims);
      auto values = read_as<float>(st, key);
      if (values.size() != tensor.bytes / sizeof(float) ||
          !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("magi2: invalid DWD weights");
      return values;
    };
    return {read("magi2_dwd.proj.weight", {k_rank, hidden}),
            read("magi2_dwd.rgb.weight", {k_stride, k_rank, k_patch}),
            read("magi2_dwd.rgb.bias", {k_stride, k_patch})};
  }
};

struct Layout {
  std::size_t projection, weight, bias, features, rgb, invalid, frame_bytes, bytes;
};

inline Layout layout(int hidden, int t, int h, int w) {
  if (hidden <= 0 || t <= 0 || h <= 0 || w <= 0) throw std::invalid_argument("magi2: invalid DWD geometry");
  Layout l{};
  const auto take = [&](std::size_t bytes) {
    const auto start = l.bytes;
    l.bytes = checked::add(start, checked::round_up(bytes, 256u));
    return start;
  };
  const auto hw = checked::mul(std::size_t(h), std::size_t(w));
  l.frame_bytes = checked::mul(hw, k_patch);
  if (l.frame_bytes > 0x7fffffffu) throw std::invalid_argument("magi2: DWD frame too large");
  l.projection = take(checked::mul(std::size_t(hidden), k_rank * sizeof(float)));
  l.weight = take(k_stride * k_rank * k_patch * sizeof(float));
  l.bias = take(k_stride * k_patch * sizeof(float));
  l.features = take(checked::mul(checked::mul(hw, std::size_t(t)), k_rank * sizeof(float)));
  l.rgb = take(l.frame_bytes);
  l.invalid = take(sizeof(int));
  return l;
}

}
}
