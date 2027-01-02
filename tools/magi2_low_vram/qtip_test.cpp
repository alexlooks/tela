#include "qtip.h"
#include "models/magi2/kernels/qtip_plan.h"
#include "models/magi2/kernels/qtip_pair.h"
#include "models/magi2/config.h"
#include <cstring>
#include <array>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <vector>

namespace {
void check(bool ok) {
  if (!ok) throw std::runtime_error("QTIP mismatch");
}

template <class T>
std::vector<T> read_prefix(const std::filesystem::path& path, std::size_t count) {
  std::vector<T> data(count);
  std::ifstream file(path, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(data.data()), count * sizeof(T))) throw std::runtime_error(path.string());
  return data;
}

void test_blocks() {
  namespace plan = tela::magi2::qtip;
  constexpr std::size_t gib = 1ull << 30;
  check(plan::resolve_block(0, 8 * gib) == 0);
  check(plan::resolve_block(64, 16 * gib) == 64);
  check(!plan::valid_block(16) && !plan::valid_block(512));
  for (int block : {32, 64, 128, 256}) {
    const int budget = block == 32 ? 8 : block == 64 ? 10 : block == 128 ? 12 : 16;
    check(plan::valid_block(block) && plan::resolve_block(-1, budget * gib) == block);
    for (int expert = 0; expert < 256; ++expert) {
      plan::Tile tile{expert, 3 * expert, 3, -1};
      const int group = plan::localize(tile, block);
      check(group >= 0 && group < 256 / block && tile.expert >= 0 && tile.expert < block);
      check(group * block + tile.expert == expert && tile.pair_begin == 3 * expert && tile.pairs == 3 && tile.pad == -1);
    }
  }
}

void test() {
  std::array<float, 2048> table{};
  std::iota(table.begin(), table.end(), 0.f);
  std::array<std::uint8_t, 32> packed{};
  std::array<std::uint8_t, 2> scales{56, 64};
  std::array<float, 128> out{};
  for (unsigned pair = 0; pair < 65536; ++pair) {
    packed[15] = pair >> 8;
    packed[16] = pair & 255;
    qtip::decode_row(packed, scales, 0.5f, table, out);
    const unsigned prev = packed[15], cur = packed[16];
    const unsigned a = (prev % 4) * 256 + (prev / 16) * 16 + cur % 16;
    const unsigned b = (prev / 16 % 4) * 256 + (cur % 16) * 16 + cur / 16;
    check(out[64] == 2 * a && out[65] == 2 * a + 1 && out[66] == 2 * b && out[67] == 2 * b + 1);
    std::array<float, 4> parallel{};
    tela::magi2::qtip::unpack_byte(prev, cur, table.data(), 2.f, 0.5f, parallel.data());
    for (int k = 0; k < 4; ++k) check(out[64 + k] == parallel[k]);
    check(out[60] == prev % 16 && out[61] == prev % 16 + 0.5f);
  }
  check(qtip::e4m3fn(1) == 1.f / 512 && qtip::e4m3fn(126) == 448 && qtip::e4m3fn(184) == -1);
  for (int i : {0, 1}) {
    try {
      scales[0] = i ? 127 : 56;
      qtip::decode_row(packed, scales, 1, table, std::span(out).first(i ? 128 : 127));
      check(false);
    } catch (const std::invalid_argument&) {
    }
  }
}

namespace m = tela::models::magi2;

template <class T>
std::vector<T> read_prefix(const tela::Safetensors& st, const m::QtipSlice& slice, std::size_t count) {
  check(count <= slice.bytes / sizeof(T));
  std::vector<T> data(count);
  const auto src = st.slice(slice.tensor);
  if (src.file)
    src.file->read_cached(src.offset_bytes + slice.offset, data.data(), count * sizeof(T));
  else
    std::memcpy(data.data(), src.ptr() + slice.offset, count * sizeof(T));
  return data;
}

template <int cols>
void verify_sample(const std::vector<std::uint8_t>& packed, const std::vector<std::uint8_t>& scales,
                   const std::vector<float>& channels, const std::vector<float>& table, double rms) {
  constexpr int rows = 32768 / cols;
  constexpr int stride = cols / 4;
  std::array<float, cols> row{};
  double sum = 0, squared_error = 0;
  for (int i = 0; i < rows; ++i) {
    qtip::decode_row(std::span(packed).subspan(i * stride, stride), std::span(scales).subspan(i * cols / 64, cols / 64),
                     channels[i], table, row);
    std::array<float, cols> raw{};
    qtip::decode_row(std::span(packed).subspan(i * stride, stride), std::span(scales).subspan(i * cols / 64, cols / 64),
                     1.f, table, raw);
    const float step = qtip::row_step(raw);
    const float scale = step * channels[i];
    for (int j = 0; j < stride; ++j) {
      std::array<float, 4> decoded{};
      const int idx = i * stride + j;
      tela::magi2::qtip::unpack_byte(j ? packed[idx - 1] : 0, packed[idx], table.data(), qtip::e4m3fn(scales[idx / 16]),
                                     channels[i], decoded.data());
      for (int k = 0; k < 4; ++k) {
        const float x = row[4 * j + k];
        check(x == decoded[k]);
        const float code = std::nearbyint(raw[4 * j + k] / step);
        const unsigned word = tela::kernels::moe::qtip::pack_four(j ? packed[idx - 1] : 0, packed[idx], table.data(),
                                                                  qtip::e4m3fn(scales[idx / 16]), step);
        check(((word >> (8 * k)) & 255u) == (static_cast<unsigned>(int(code)) & 255u));
        const double error = x - code * scale;
        check(std::abs(code) <= 127 && std::abs(error) <= 0.501 * std::abs(scale));
        squared_error += error * error;
        sum += double(x) * x;
      }
    }
  }
  std::cout << "INT8 relative L2 " << std::sqrt(squared_error / sum) << '\n';
  check(std::abs(std::sqrt(sum / 32768) - rms) < 1e-10);
  std::cout << rows << " x " << cols << " sample RMS " << std::sqrt(sum / 32768) << '\n';
}

template <int cols>
void sample(const std::filesystem::path& dir, double rms) {
  verify_sample<cols>(read_prefix<std::uint8_t>(dir / "weight.bin", 8192),
                      read_prefix<std::uint8_t>(dir / "weight_s_rel.bin", 512),
                      read_prefix<float>(dir / "weight_s_channel.bin", 32768 / cols),
                      read_prefix<float>(dir / "weight_codebook_qtip.bin", 2048), rms);
}

template <int cols>
void sample_head(const tela::Safetensors& st, const m::Config& cfg, double rms) {
  constexpr bool up = cols == 512;
  const auto prefix = up ? "block.layers.2.mlp.moe_mlp.W_gate_up" : "block.layers.2.mlp.moe_mlp.W_down";
  const auto head = m::qtip_head(st, prefix, 0, cfg.moe_heads, cfg.moe_experts,
                                 up ? 2 * cfg.expert_intermediate : cfg.moe_d_head(), cols);
  verify_sample<cols>(read_prefix<std::uint8_t>(st, head.codes, 8192),
                      read_prefix<std::uint8_t>(st, head.relative, 512),
                      read_prefix<float>(st, head.channels, 32768 / cols),
                      read_prefix<float>(st, head.codebook, 2048), rms);
}
}

int main(int argc, char** argv) try {
  if (argc > 2) throw std::invalid_argument("expected a sample directory or the reference checkpoint");
  test_blocks();
  test();
  if (argc == 2) {
    const std::filesystem::path dir(argv[1]);
    constexpr double up = 0.01771681925025326, down = 0.01721251787809333;
    if (std::filesystem::is_regular_file(dir)) {
      const tela::Safetensors st(dir);
      m::QuantSummary q{};
      const auto cfg = m::Config::load(st, &q);
      check(q.moe_w13_format == m::WeightFormat::qtip_tcq_2bit && q.moe_w2_format == m::WeightFormat::qtip_tcq_2bit);
      sample_head<512>(st, cfg, up);
      sample_head<2048>(st, cfg, down);
    } else {
      sample<512>(dir, up);
      if (std::filesystem::exists(dir / "down" / "weight.bin")) sample<2048>(dir / "down", down);
    }
  }
  std::cout << "65536 QTIP pairs OK\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
