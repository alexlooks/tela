#pragma once

#include <cstddef>

namespace tela::magi2::qtip {

// 0 keeps the original full-head hoist. -1 selects the experimental budget policy.
constexpr bool valid_block(int value) {
  return value == -1 || value == 0 || value == 32 || value == 64 || value == 128 || value == 256;
}

constexpr int resolve_block(int requested, std::size_t usable_bytes) {
  constexpr std::size_t gib = 1ull << 30;
  if (requested != -1) return requested;
  if (usable_bytes <= 8 * gib) return 32;
  if (usable_bytes <= 10 * gib) return 64;
  if (usable_bytes <= 12 * gib) return 128;
  return 256;
}

struct Tile {
  int expert, pair_begin, pairs, pad;
};

// Only the expert index becomes local. Pair offsets still index the original route.
#ifdef __CUDACC__
__host__ __device__
#endif
    inline int localize(Tile& tile, int block) {
  const int group = tile.expert / block;
  tile.expert -= group * block;
  return group;
}
}
