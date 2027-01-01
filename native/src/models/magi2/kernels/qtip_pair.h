#pragma once

#include <cstdint>

namespace tela::magi2::qtip {

#ifdef __CUDACC__
__host__ __device__
#endif
    inline void unpack_byte(unsigned prev, unsigned cur, const float* table, float relative, float channel,
                            float* dst) {
  const unsigned a = (prev & 3u) * 256 + (prev & 240u) + (cur & 15u);
  const unsigned b = ((prev >> 4) & 3u) * 256 + (cur & 15u) * 16 + (cur >> 4);
  for (unsigned i = 0; i < 2; ++i) {
    dst[i] = table[2 * a + i] * relative * channel;
    dst[2 + i] = table[2 * b + i] * relative * channel;
  }
}

}
