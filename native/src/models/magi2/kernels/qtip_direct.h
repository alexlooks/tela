#pragma once

#include "core/cuda_raii.h"
#include "kernels/moe/moe.h"
#include "models/magi2/kernels/qtip.h"
#include "nn/ctx.h"

namespace tela::magi2::qtip {

// Keep only row statistics across token chunks. The compressed head stays
// leased until the final MMA launch because tiles read it directly.
struct DirectHead {
  using Work = seppia::kernels::moe::RouteWork;
  using Expert = tela::kernels::moe::AsymW4A8Expert;
  Expert expert;
  float *up_steps, *down_steps;
  nn::Workspace act, temp;
  __nv_bfloat16* down;

  DirectHead(nn::Ctx& c, const Expert& src, const Work& work, int chunk, const std::uint32_t* mask, cudaStream_t stream)
      : expert(src) {
    const auto& s = work.shape;
    up_steps = c.alloc<float>(s.experts, 2 * s.inter).data;
    down_steps = c.alloc<float>(s.experts, s.hidden).data;
    auto* up_scale = c.alloc<float>(s.experts, 2 * s.inter).data;
    auto* down_scale = c.alloc<float>(s.experts, s.hidden).data;
    act = c.alloc_ws(tela::kernels::moe::asym_w4a8_fused_act_bytes(s, chunk));
    temp = c.alloc_ws(tela::kernels::moe::asym_w4a8_up_act_workspace_bytes(s, chunk));
    down = c.alloc<__nv_bfloat16>(chunk * s.top_k, s.hidden).data;
    if (c.is_measuring()) return;
    CUDA_CHECK(row_stats(src.w13_codes, src.w13_s_rel, src.w13_codebook, src.w13_s_channel,
                         std::size_t(s.experts) * 2 * s.inter, s.hidden, up_steps, up_scale, stream, mask,
                         2 * s.inter));
    CUDA_CHECK(row_stats(src.w2_codes, src.w2_s_rel, src.w2_codebook, src.w2_s_channel,
                         std::size_t(s.experts) * s.hidden, s.inter, down_steps, down_scale, stream, mask, s.hidden));
    expert.w13_s_channel = up_scale;
    expert.w2_s_channel = down_scale;
  }

  void run(const Work& work, const __nv_bfloat16* input, int tokens, cudaStream_t stream) const {
    tela::kernels::moe::wgemm_up_asym_w4a8_preunpacked_i8(expert, nullptr, input, tokens, work, act.data, act.bytes,
                                                          temp.data, temp.bytes, stream, false, up_steps);
    tela::kernels::moe::wgemm_down_qtip_i8(expert, down_steps, act.data, act.bytes, tokens, work, down, stream);
  }
};
}
