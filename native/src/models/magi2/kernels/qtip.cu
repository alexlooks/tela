#include "models/magi2/kernels/qtip.h"
#include "models/magi2/kernels/qtip_pair.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace tela::magi2::qtip {
namespace {

template <int Cols>
__global__ void unpack_rows(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                            const float* channels, std::int8_t* output, float* scales) {
  constexpr int stride = Cols / 4;
  constexpr int threads = 128;
  constexpr int count = stride / threads;
  const std::size_t row = blockIdx.x;
  const int tid = threadIdx.x;
  __shared__ float maxima[4];
  float values[count][4];
  float peak = 1.e-20f;
  bool invalid = false;
#pragma unroll
  for (int n = 0; n < count; ++n) {
    const int j = n * threads + tid;
    const std::size_t pos = row * stride + j;
    __nv_fp8_e4m3 scale;
    scale.__x = relative[pos / 16];
    unpack_byte(j ? codes[pos - 1] : 0, codes[pos], table, static_cast<float>(scale), 1.f, values[n]);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      invalid |= (__float_as_uint(values[n][k]) & 0x7f800000u) == 0x7f800000u;
      peak = fmaxf(peak, fabsf(values[n][k]));
    }
  }
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
  if ((tid & 31) == 0) maxima[tid / 32] = peak;
  if (__syncthreads_or(invalid)) {
    if (tid == 0) scales[row] = __uint_as_float(0x7fc00000u);
    for (int k = tid; k < Cols; k += threads) output[row * Cols + k] = 0;
    return;
  }
  const float step = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])) / 127.f;
  if (tid == 0) scales[row] = step * channels[row];
#pragma unroll
  for (int n = 0; n < count; ++n) {
    const char4 packed = make_char4(static_cast<signed char>(__float2int_rn(values[n][0] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][1] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][2] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][3] / step)));
    reinterpret_cast<char4*>(output)[row * stride + n * threads + tid] = packed;
  }
}

}

cudaError_t unpack_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, std::int8_t* output, float* scales,
                      cudaStream_t stream) {
  if (!codes || !relative || !table || !channels || !output || !scales || !rows || rows > 0x7fffffff)
    return cudaErrorInvalidValue;
  if (reinterpret_cast<std::uintptr_t>(output) % alignof(char4)) return cudaErrorInvalidValue;
  const unsigned grid = static_cast<unsigned>(rows);
  if (cols == 512)
    unpack_rows<512><<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales);
  else if (cols == 2048)
    unpack_rows<2048><<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

}
