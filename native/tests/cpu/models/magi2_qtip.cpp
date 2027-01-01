#include "models/magi2/config.h"

#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace m = tela::models::magi2;
using m::WeightFormat;
using tela::Dtype;

enum class Case {
  valid,
  bad_l,
  bad_experts,
  bad_scale,
  bad_table,
  unpaired,
  mixed,
  dense,
  missing,
  wrong_cols,
  mixed_layers
};

struct Fixture {
  fs::path path;
  Fixture()
      : path(fs::temp_directory_path() /
             ("tela-qtip-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) {
    if (!fs::create_directory(path)) throw std::runtime_error("temporary directory collision");
  }
  ~Fixture() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

void write_case(const fs::path& path, Case test) {
  std::vector<std::pair<std::string, tela::TensorView>> tensors;
  const std::vector<std::byte> data(2 * 1024 * 1024);
  const auto add = [&](const std::string& name, Dtype dtype, std::vector<std::int64_t> shape) {
    std::size_t bytes = dtype == Dtype::f32 ? 4 : 1;
    for (auto dim : shape) bytes *= dim;
    if (bytes > data.size()) throw std::logic_error("fixture overflow");
    tensors.emplace_back(name, tela::TensorView{dtype, shape, data.data(), bytes});
  };
  std::string json =
      R"({"format":"qtip_tcq_2bit","group_size":64,"convrot_groupsize":256,"trellis_l":10,"trellis_s":64,"trellis_v":2,"trellis_r":2,"num_experts":2})";
  if (test == Case::bad_l) json.replace(json.find(":10"), 3, ":12");
  if (test == Case::bad_experts) json[json.size() - 2] = '3';
  const auto meta = [&](const std::string& base) {
    tensors.emplace_back(base + ".comfy_quant", tela::TensorView{Dtype::u8,
                                                                 {static_cast<std::int64_t>(json.size())},
                                                                 reinterpret_cast<const std::byte*>(json.data()),
                                                                 json.size()});
  };
  const std::string dense = "block.layers.0.attention.linear_qkv";
  add(dense + ".weight", Dtype::f32, {1});
  if (test == Case::dense) meta(dense);
  for (bool up : {true, false}) {
    if (!up && test == Case::unpaired) continue;
    const std::string base = std::string("block.layers.2.mlp.moe_mlp.") + (up ? "W_gate_up" : "W_down");
    const int cols = up ? 512 : 2048;
    const int rows = up ? 4096 : 512;
    add(base + ".weight", Dtype::u8, {2, rows, cols / 4 + (test == Case::wrong_cols)});
    add(base + ".weight_s_channel", Dtype::f32, {2, rows});
    add(base + ".weight_s_rel", test == Case::bad_scale ? Dtype::u8 : Dtype::f8_e4m3, {2, rows, cols / 64});
    if (test != Case::missing)
      add(base + ".weight_codebook_qtip", Dtype::f32, {test == Case::bad_table ? 512 : 1024, 2});
    if (test == Case::mixed) add(base + ".weight_codebook", Dtype::f32, {16});
    meta(base);
  }
  tela::write_safetensors(path, tensors);
}

void verify(Case test) {
  Fixture fixture;
  const auto file = fixture.path / "model.safetensors";
  write_case(file, test);
  const tela::Safetensors st(file);
  auto cfg = m::Config::magi2_482b();
  cfg.moe_experts = 1;
  cfg.moe_top_k = 1;
  cfg.moe_heads = 2;
  cfg.split_merge_intermediate = 1024;
  cfg.moe_last_layer = test == Case::mixed_layers ? 3 : 2;
  m::QuantSummary summary{};
  try {
    m::validate_quant_metadata(st, cfg, &summary);
  } catch (const std::runtime_error& e) {
    const char* expected = "invalid QTIP-2 expert format";
    switch (test) {
      case Case::valid:
        throw;
      case Case::bad_scale:
        expected = "weight_s_rel";
        break;
      case Case::bad_table:
        expected = "weight_codebook_qtip";
        break;
      case Case::unpaired:
        expected = "requires paired";
        break;
      case Case::dense:
        expected = "unsupported .comfy_quant";
        break;
      case Case::missing:
        expected = "unsupported .comfy_quant";
        break;
      case Case::mixed_layers:
        expected = "mixed QTIP";
        break;
      case Case::wrong_cols:
        expected = "W_gate_up.weight";
        break;
      default:
        break;
    }
    if (std::string_view(e.what()).find(expected) == std::string_view::npos) throw;
    return;
  }
  if (test != Case::valid || summary.moe_w13_format != WeightFormat::qtip_tcq_2bit ||
      summary.moe_w2_format != WeightFormat::qtip_tcq_2bit || summary.convrot_groupsize != 256)
    throw std::runtime_error("unexpected loader result " + std::to_string(static_cast<int>(test)));
  const auto slice = [&](int head) {
    return m::qtip_head(st, "block.layers.2.mlp.moe_mlp.W_gate_up", head, 2, 1, 4096, 512);
  };
  const auto second = slice(1);
  if (second.codes.offset != 4096 * 128 || second.relative.offset != 4096 * 8 ||
      second.channels.offset != 4096 * sizeof(float) || second.codebook.offset != 0 ||
      &second.codebook.tensor != &slice(0).codebook.tensor)
    throw std::runtime_error("incorrect QTIP head slicing");
  try {
    (void)slice(2);
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::runtime_error("accepted invalid QTIP head");
}
}

int main(int argc, char** argv) try {
  if (argc == 2) {
    const tela::Safetensors st(argv[1]);
    m::QuantSummary q{};
    const auto cfg = m::Config::load(st, &q);
    std::cout << "layers=" << cfg.num_layers << " experts=" << cfg.moe_total_experts()
              << " qtip_up=" << (q.moe_w13_format == WeightFormat::qtip_tcq_2bit)
              << " qtip_down=" << (q.moe_w2_format == WeightFormat::qtip_tcq_2bit) << '\n';
    return q.moe_w13_format == WeightFormat::qtip_tcq_2bit && q.moe_w2_format == WeightFormat::qtip_tcq_2bit ? 0 : 3;
  }
  if (argc != 1) return 2;
  for (auto test : {Case::valid, Case::bad_l, Case::bad_experts, Case::bad_scale, Case::bad_table, Case::unpaired,
                    Case::mixed, Case::dense, Case::missing, Case::wrong_cols, Case::mixed_layers})
    verify(test);
  std::cout << "QTIP loader 11 cases OK\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
