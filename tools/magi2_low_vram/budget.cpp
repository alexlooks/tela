#include "core/tier_plan.h"
#include "models/magi2/vram_plan.h"

#include <charconv>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
namespace m = tela::models::magi2;
namespace core = tela::core;
constexpr std::size_t mib = 1u << 20;

void require(bool ok) {
  if (!ok) throw std::runtime_error("planner invariant failed");
}

int number(std::string_view arg) {
  int n = 0;
  const auto end = arg.data() + arg.size();
  const auto [ptr, ec] = std::from_chars(arg.data(), end, n);
  if (ec != std::errc{} || ptr != end || n < 0 || n > 1048576)
    throw std::invalid_argument("expected integer 0..1048576");
  return n;
}

void boundaries(m::VramPlanInput in) {
  in.allow_resident_weights = false;
  in.total_usable_bytes = 0;
  const auto low = m::plan_vram(in);
  require(!low.fits && low.min_required_bytes > 0);
  in.total_usable_bytes = low.min_required_bytes;
  const auto exact = m::plan_vram(in);
  require(exact.fits && exact.peak_bytes == in.total_usable_bytes && exact.weight_vram_target == 0);
  in.prefetch_extra = 3;
  require(m::plan_vram(in).ring_slots == in.min_ring_slots);
  const auto minimum = in.total_usable_bytes;
  in.total_usable_bytes += 8 * in.piece_bytes.front();
  for (const int depth : {0, 1, 2, 3}) {
    in.prefetch_extra = depth;
    const auto v = m::plan_vram(in);
    require(v.fits && v.peak_bytes <= in.total_usable_bytes && v.ring_slots == in.min_ring_slots + depth);
  }
  in.prefetch_extra = -2;
  in.pcie_gbps = 1;
  require(m::plan_vram(in).ring_slots == in.min_ring_slots + 3);
  in.pcie_gbps = 256;
  require(m::plan_vram(in).ring_slots == in.min_ring_slots);
  in.total_usable_bytes = minimum;
  --in.total_usable_bytes;
  require(!m::plan_vram(in).fits);
  in.allow_resident_weights = true;
  in.total_usable_bytes = std::size_t{1024} * 1024 * mib;
  const auto full = m::plan_vram(in);
  require(full.fits && full.all_resident && full.ring_slots == 0);
}
}

int main(int argc, char** argv) try {
  using tela::plan::StepCache;
  using tela::plan::step_cache_for_steps;
  static_assert(step_cache_for_steps(StepCache::reuse, 4) == StepCache::reuse);
  m::SamplerArenaSpec spec{.vid_elems = 65536, .aud_elems = 4096};
  const auto baseline = m::sampler_arena_bytes(spec);
  for (auto mode : {StepCache::tea, StepCache::taylor}) {
    spec.step_cache = mode;
    spec.steps = 4;
    const auto short_run = m::plan_sampler_arena(spec);
    require(short_run.sc_prev_v == 0 && short_run.sc_prev_a == 0 && short_run.sc_prev2_v == 0 &&
            short_run.sc_prev2_a == 0 && short_run.sc_sums == 0 && short_run.sc_bad_flag != 0);
    spec.steps = 5;
    require(short_run.total_bytes >= baseline && m::sampler_arena_bytes(spec) > short_run.total_bytes);
    require(step_cache_for_steps(mode, 6) == mode);
  }
  const bool qtip = argc == 2 && std::string_view(argv[1]) == "--qtip";
  const bool suite = argc == 1 || qtip;
  if (!suite && argc != 8)
    throw std::invalid_argument(
        "budget [--qtip] or budget [usable_MiB pin_MiB fixed_MiB base_scratch_MiB upload_MiB rows piece_MiB]");
  const auto arg = [&](int i, int fallback) { return suite ? fallback : number(argv[i]); };
  const auto cfg = m::Config::magi2_482b();
  const int count = (cfg.moe_last_layer - cfg.moe_first_layer + 1) * cfg.moe_heads;
  const int piece = arg(7, 432);
  if (!piece || piece > 1024 || !arg(6, 66769)) throw std::invalid_argument("piece 1..1024 MiB, rows > 0");
  const auto elements = std::size_t(cfg.moe_experts) * 3 * cfg.expert_intermediate * cfg.moe_d_head();
  const auto scales = std::size_t(cfg.moe_experts) * (2 * cfg.expert_intermediate + cfg.moe_d_head()) * sizeof(float);
  const auto packed = elements / 4 + elements / 64 + scales + 2 * 2048 * sizeof(float);
  const auto block = qtip ? packed : piece * mib;
  if (qtip) {
    std::cout << "QTIP packed_head_MiB=" << double(packed) / mib
              << " unpack_scratch_MiB=" << double(elements + scales) / mib << '\n';
  }
  const std::vector<std::size_t> sizes(count, block);
  const std::vector<core::PieceSpec> specs(count, core::PieceSpec{block, 0});
  m::VramPlanInput in{};
  in.piece_bytes = sizes;
  in.fixed_work_bytes = arg(3, 2048) * mib;
  in.base_dit_scratch_bytes = arg(4, 3584) * mib + (qtip ? elements + scales : 0);
  in.upload_scratch_bytes = arg(5, 128) * mib;
  in.total_rows = arg(6, 66769);
  in.moe_bytes_per_token = m::moe_scratch_bytes_per_token(cfg, false);
  if (suite) boundaries(in);
  std::cout << "synthetic MoE heads only, MiB: usable pin fit min peak ring chunk gpu host disk\n";
  const auto probe = [&](int usable, int pin) {
    in.total_usable_bytes = usable * mib;
    const auto v = m::plan_vram(in);
    std::cout << usable << ' ' << pin << ' ' << v.fits << ' ' << (v.min_required_bytes + mib - 1) / mib;
    if (!v.fits) {
      std::cout << " - - - - - -\n";
      return false;
    }
    core::TierPlanInput tier{};
    tier.vram_budget_bytes = v.weight_vram_target;
    tier.host_pin_budget_bytes = pin * mib;
    tier.order = core::PlacementOrder::interleaved;
    const auto t = core::plan_tiers(specs, tier);
    require(v.peak_bytes <= in.total_usable_bytes && t.vram_bytes <= tier.vram_budget_bytes &&
            t.host_pinned_bytes <= tier.host_pin_budget_bytes &&
            t.vram_bytes + t.host_pinned_bytes + t.disk_bytes == sizes.size() * sizes.front());
    std::cout << ' ' << v.peak_bytes / mib << ' ' << v.ring_bytes / mib << ' ' << v.moe_token_chunk << ' '
              << t.vram_bytes / mib << ' ' << t.host_pinned_bytes / mib << ' ' << t.disk_bytes / mib << '\n';
    return true;
  };
  if (!suite) return probe(arg(1, 0), arg(2, 0)) ? 0 : 2;
  require(!probe(6144, 0));
  for (int usable : {7168, 11264})
    for (int pin : {0, 20480, 49152}) require(probe(usable, pin));
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
