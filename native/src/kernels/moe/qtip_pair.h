#pragma once

#include <cstdint>
#include <cmath>

namespace tela::kernels::moe::qtip {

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

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
    unsigned pack_four(unsigned prev, unsigned cur, const float* table, float relative, float step) {
  float values[4];
  unpack_byte(prev, cur, table, relative, 1.f, values);
  unsigned result = 0;
  for (int b = 0; b < 4; ++b) {
#ifdef __CUDA_ARCH__
    const int q = __float2int_rn(values[b] / step);
#else
    const int q = static_cast<int>(std::nearbyint(values[b] / step));
#endif
    result |= (static_cast<unsigned>(q) & 255u) << (8 * b);
  }
  return result;
}
}
