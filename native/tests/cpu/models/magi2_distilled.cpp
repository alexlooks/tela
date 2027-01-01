#include "engine/options.h"
#include "models/magi2/config.h"
#include "models/magi2/distilled.h"
#include "models/magi2/options.h"

#include <chrono>
#include <iostream>
#include <limits>

namespace {
namespace m = tela::models::magi2;
namespace d = m::dwd;
namespace fs = std::filesystem;

void check(bool condition) {
  if (!condition) throw std::runtime_error("MAGI-2 distilled test failed");
}

void rejects(auto&& action) {
  try {
    action();
  } catch (const std::exception&) {
    return;
  }
  throw std::runtime_error("expected rejection");
}

void test_schedule() {
  const auto two = m::piflow_schedule(2, 12, 3);
  check(two.video_ts.size() == 3 && two.video_ts.front() == 1.f && two.video_ts.back() == 0.f);
  check(std::abs(two.video_ts[1] - 6.f / 7.f) < 1.e-6f && std::abs(two.audio_ts[1] - 0.6f) < 1.e-6f);
  const auto four = m::piflow_schedule(4, 1, 1);
  const std::array raw{1.f, 5.f / 7, 3.f / 7, 1.f / 7, 0.f};
  check(four.audio_ts == four.video_ts && four.video_ts.size() == raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i) check(std::abs(four.video_ts[i] - raw[i]) < 1.e-6f);
  rejects([] { m::piflow_schedule(6, 7, 3); });
  rejects([] { m::piflow_schedule(2, 0, 3); });
  check(m::build_schedule(6, {}, 1, 1).video_ts.size() == 7);
}

void test_options() {
  tela::engine::Options o{};
  o.sampler_name = "piflow";
  o.steps = 4;
  rejects([&] { m::parse_extras(o); });
  o.loras.emplace_back().path = "pi.safetensors";
  check(m::parse_extras(o).sampler == tela::model::Sampler::piflow);
  o.loras.front().blocks.set(2);
  rejects([&] { m::parse_extras(o); });
  o.loras.front().blocks = {};
  o.extra = {"magi2-dwd=head.safetensors"};
  check(m::parse_extras(o).dwd_head == "head.safetensors");
  o.steps = 6;
  rejects([&] { m::parse_extras(o); });
  o.sampler_name = "euler";
  check(m::parse_extras(o).sampler == tela::model::Sampler::euler);
  o.is_decode = false;
  rejects([&] { m::parse_extras(o); });
  o.is_decode = true;
  for (auto option : {"step-cache=tea", "turbo-vae=vae", "resume=bad", "magi2-dwd=other"}) {
    o.extra = {"magi2-dwd=head", option};
    rejects([&] { m::parse_extras(o); });
  }
  o.extra = {"turbo-vae=vae"};
  check(m::parse_extras(o).dwd_head.empty());
}

struct Fixture {
  fs::path root = fs::temp_directory_path() /
                  ("tela-dwd-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  Fixture() { check(fs::create_directory(root)); }
  ~Fixture() {
    std::error_code ec;
    fs::remove_all(root, ec);
  }
};

void write_head(const fs::path& file, int hidden, int steps, const std::vector<float>& proj,
                const std::vector<float>& weight, const std::vector<float>& bias) {
  if (fs::exists(file)) throw std::runtime_error("refusing to overwrite a file");
  std::vector<std::pair<std::string, tela::TensorView>> tensors;
  const auto add = [&](const char* key, std::vector<std::int64_t> shape, const std::vector<float>& values) {
    tensors.emplace_back(key, tela::TensorView{tela::Dtype::f32, shape,
                         reinterpret_cast<const std::byte*>(values.data()), values.size() * sizeof(float)});
  };
  add("magi2_dwd.proj.weight", {64, hidden}, proj);
  add("magi2_dwd.rgb.weight", {4, 64, 768}, weight);
  add("magi2_dwd.rgb.bias", {4, 768}, bias);
  const std::vector<std::pair<std::string, std::string>> meta{
      {"tela_magi2_dwd", "v1-" + std::to_string(steps)}, {"test_only", "synthetic"}};
  tela::write_safetensors(file, tensors, meta);
}

void write_test_head(const fs::path& file) {
  constexpr int hidden = m::Config::magi2_482b().mhc_dim();
  std::vector<float> projection(d::k_rank * hidden), weights(d::k_stride * d::k_rank * d::k_patch);
  std::vector<float> bias(d::k_stride * d::k_patch);
  for (int phase = 0; phase < d::k_stride; ++phase) {
    for (int i = 0; i < d::k_patch; ++i) {
      const int y = i / (16 * 3), x = i / 3 % 16;
      bias[phase * d::k_patch + i] = (i % 3 == 0 ? x / 16.f : i % 3 == 1 ? y / 16.f : phase / 32.f) - 0.5f;
    }
  }
  write_head(file, hidden, 6, projection, weights, bias);
  check(d::Head::load(file, hidden, 6).bias == bias);
  std::cout << "Synthetic 6-step DWD grid only. No trained weights.\n";
}

void test_head() {
  Fixture tmp;
  const auto file = tmp.root / "head.safetensors";
  std::vector<float> proj(64 * 16, 0.25f), weight(4 * 64 * 768), bias(4 * 768);
  for (int phase = 0; phase < 4; ++phase) {
    for (int c = 0; c < 768; ++c) {
      weight[(phase * 64 + 63) * 768 + c] = 1.f;
      bias[phase * 768 + c] = static_cast<float>(1000 * phase + c);
    }
  }
  write_head(file, 16, 4, proj, weight, bias);
  const auto head = d::Head::load(file, 16, 4);
  check(head.projection == proj && head.weight == weight && head.bias == bias);
  rejects([&] { d::Head::load(file, 16, 2); });
  rejects([&] { d::Head::load(file, 32, 4); });
  rejects([&] { m::require_distilled_format(tela::Safetensors(file), "tela_magi2_piflow", 4); });
  const auto bad = tmp.root / "nan.safetensors";
  bias.back() = std::numeric_limits<float>::quiet_NaN();
  write_head(bad, 16, 4, proj, weight, bias);
  rejects([&] { d::Head::load(bad, 16, 4); });

  const auto l = d::layout(16, 3, 2, 3);
  check(l.frame_bytes == 32 * 48 * 3 && l.rgb >= l.features + 18 * 64 * sizeof(float) &&
        l.invalid >= l.rgb + l.frame_bytes && l.bytes >= l.invalid + sizeof(int));
  rejects([] { d::layout(16, 1, 0, 1); });
  rejects([] { d::layout(16, 1, 100000, 100000); });
  std::vector<float> features(18 * 64);
  for (int row = 0; row < 18; ++row) features[row * 64 + 63] = 10000.f * row;
  for (int frame = 0; frame < 9; ++frame) {
    const int t = (frame + 3) / 4;
    const int phase = frame ? (frame + 3) % 4 : 0;
    for (int i = 0; i < 32 * 48 * 3; ++i) {
      const int x = i / 3 % 48, y = i / (3 * 48);
      const int row = t * 6 + y / 16 * 3 + x / 16;
      const int c = (y % 16 * 16 + x % 16) * 3 + i % 3;
      const auto p = d::locate(frame, 2, 3, i);
      check(d::predict(p, features.data(), head.weight.data(), head.bias.data()) == 10000 * row + phase * 1000 + c);
    }
  }
}
}

int main(int argc, char** argv) try {
  if (argc == 3 && std::string_view(argv[1]) == "--write-test-head") {
    write_test_head(argv[2]);
    return 0;
  }
  if (argc != 1) return 2;
  test_schedule();
  test_options();
  test_head();
  std::cout << "MAGI-2 distilled schedule, options and DWD pixel layout OK\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
