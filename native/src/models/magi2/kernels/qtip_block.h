#pragma once

#include "core/cuda_raii.h"
#include "kernels/moe/moe.h"
#include "models/magi2/kernels/qtip.h"
#include "models/magi2/kernels/qtip_plan.h"
#include "nn/ctx.h"

#include <algorithm>
#include <cstddef>

namespace tela::magi2::qtip {
namespace km = tela::kernels::moe;
namespace sm = seppia::kernels::moe;

static_assert(sizeof(Tile) == sizeof(sm::TileArgs) && offsetof(sm::TileArgs, expert) == 0);

// Scratch lives for one head. All up groups finish before any down group reads
// activations. This also permits the two projections to alias the weight buffer.
struct BlockedHead {
  int block, groups;
  bool fused;
  nn::Workspace weight, activation, temp;
  float *scales, *steps;
  sm::TileArgs* tiles;
  int* counts;
  __nv_bfloat16* down;

  BlockedHead(nn::Ctx& c, const sm::RouteWork& work, int chunk, int size, bool fuse, bool cache)
      : block(size), groups(size > 0 ? work.shape.experts / size : 0), fused(fuse) {
    auto s = work.shape;
    TELA_CHECK(groups > 0 && groups <= 8 && s.experts % size == 0, "invalid QTIP block layout");
    s.experts = block;
    weight = c.alloc_ws(std::max(km::asym_w4a8_up_unpacked_bytes(s), km::asym_w4a8_down_unpacked_bytes(s)));
    scales = c.alloc<float>(block, std::max(2 * s.inter, s.hidden)).data;
    steps = cache ? c.alloc<float>(work.shape.experts, 2 * s.inter + s.hidden).data : nullptr;
    activation = c.alloc_ws(fused ? km::asym_w4a8_fused_act_bytes(s, chunk)
                                  : std::size_t(chunk) * s.top_k * s.inter * sizeof(__nv_bfloat16));
    temp = c.alloc_ws(std::max(km::asym_w4a8_up_act_workspace_bytes(s, chunk),
                               fused ? std::size_t{0} : km::asym_w4a8_down_act_workspace_bytes(s, chunk)));
    down = c.alloc<__nv_bfloat16>(chunk * s.top_k, s.hidden).data;
    tiles = groups > 1 ? c.alloc<sm::TileArgs>(groups, work.max_tiles).data : nullptr;
    counts = groups > 1 ? c.alloc<int>(1, groups).data : nullptr;
  }

  void run(const km::AsymW4A8Expert& src, const sm::RouteWork& work, const __nv_bfloat16* x, int tokens,
           const std::uint32_t* mask, bool reuse, cudaStream_t stream, std::optional<km::W4A8TilePath> up_path = {},
           std::optional<km::W4A8TilePath> down_path = {}) const {
    TELA_CHECK(!mask || block % 32 == 0, "QTIP mask needs word-aligned groups");
    if (groups > 1)
      CUDA_CHECK(partition_tiles(work.tiles, work.tiles_n, work.max_tiles, block, groups, tiles, counts, stream));
    auto local = work;
    local.shape.experts = block;
    const int hidden = work.shape.hidden, inter = work.shape.inter;
    auto* buffer = static_cast<std::int8_t*>(weight.data);
    auto* act = static_cast<__nv_bfloat16*>(activation.data);
    auto decoded = src;
    decoded.w13_codes = decoded.w2_codes = decoded.w13_s_rel = decoded.w2_s_rel = nullptr;
    decoded.w13_codebook = decoded.w2_codebook = nullptr;
    decoded.w13_s_channel = decoded.w2_s_channel = scales;
    for (bool up : {true, false}) {
      const int rows = up ? 2 * inter : hidden;
      const int cols = up ? hidden : inter;
      for (int g = 0; g < groups; ++g) {
        if (groups > 1) {
          local.tiles_n = counts + g;
          local.tiles = tiles + std::size_t(g) * work.max_tiles;
        }
        const auto offset = std::size_t(g) * block * rows;
        auto* cached = steps ? steps + (up ? 0 : std::size_t(work.shape.experts) * 2 * inter) + offset : nullptr;
        CUDA_CHECK(unpack_i8(
            (up ? src.w13_codes : src.w2_codes) + offset * (cols / 4),
            (up ? src.w13_s_rel : src.w2_s_rel) + offset * (cols / 64), up ? src.w13_codebook : src.w2_codebook,
            (up ? src.w13_s_channel : src.w2_s_channel) + offset, std::size_t(block) * rows, cols, buffer, scales,
            stream, mask ? mask + g * block / 32 : nullptr, rows, cached, reuse && cached));
        if (up && fused)
          km::wgemm_up_asym_w4a8_preunpacked_i8(decoded, buffer, x, tokens, local, activation.data, activation.bytes,
                                                temp.data, temp.bytes, stream, g != 0);
        else if (up)
          km::wgemm_up_asym_w4a8_preunpacked(decoded, buffer, x, tokens, local, act, temp.data, temp.bytes, stream,
                                             up_path, g != 0);
        else if (fused)
          km::wgemm_down_asym_w4a8_preunpacked_i8(decoded, buffer, activation.data, activation.bytes, tokens, local,
                                                  down, stream);
        else
          km::wgemm_down_asym_w4a8_preunpacked(decoded, buffer, act, tokens, local, down, temp.data, temp.bytes, stream,
                                               down_path, g != 0);
      }
    }
  }
};
}
