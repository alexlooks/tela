#include "models/magi2/kernels/qtip.h"
#include "models/magi2/kernels/qtip_pair.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace tela::magi2::qtip {
namespace {

__global__ void mark(const std::int32_t* routes, int pairs, int experts, std::uint32_t* masks) {
  __shared__ unsigned local[32];
  const int tid = threadIdx.x;
  const int words = (experts + 31) / 32;
  if (tid < words) local[tid] = 0;
  __syncthreads();
  for (std::size_t i = blockIdx.x * blockDim.x + tid; i < static_cast<std::size_t>(pairs);
       i += blockDim.x * gridDim.x) {
    const unsigned expert = routes[std::size_t(blockIdx.y) * pairs + i];
    if (expert < static_cast<unsigned>(experts)) atomicOr(local + (expert >> 5), 1u << (expert & 31));
  }
  __syncthreads();
  if (tid < words && local[tid]) atomicOr(masks + blockIdx.y * words + tid, local[tid]);
}

template <int Cols, bool Select, bool Dot = false>
__global__ void unpack_rows(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                            const float* channels, std::int8_t* output, float* scales, const std::uint32_t* mask,
                            unsigned rows_per_expert, const std::int8_t* x = nullptr, std::int32_t* dots = nullptr) {
  if constexpr (Select) {
    const unsigned expert = blockIdx.x / rows_per_expert;
    if (!(mask[expert >> 5] & (1u << (expert & 31)))) return;
  }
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
    if constexpr (Dot) {
      if (!tid) dots[row] = 0;
    } else
      for (int k = tid; k < Cols; k += threads) output[row * Cols + k] = 0;
    return;
  }
  const float step = fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])) / 127.f;
  if (tid == 0) scales[row] = step * channels[row];
  int sum = 0;
#pragma unroll
  for (int n = 0; n < count; ++n) {
    const char4 packed = make_char4(static_cast<signed char>(__float2int_rn(values[n][0] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][1] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][2] / step)),
                                    static_cast<signed char>(__float2int_rn(values[n][3] / step)));
    if constexpr (Dot) {
      int w, a;
      memcpy(&w, &packed, 4);
      memcpy(&a, x + 4 * (n * threads + tid), 4);
      asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(w), "r"(a), "r"(sum));
    } else
      reinterpret_cast<char4*>(output)[row * stride + n * threads + tid] = packed;
  }
  if constexpr (Dot) {
    __shared__ int partial[4];
    for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
    if (!(tid & 31)) partial[tid / 32] = sum;
    __syncthreads();
    if (!tid) dots[row] = partial[0] + partial[1] + partial[2] + partial[3];
  }
}

}

cudaError_t mark_experts(const std::int32_t* routes, int heads, int pairs, int experts, std::uint32_t* masks,
                         cudaStream_t stream) {
  if (!routes || !masks || heads <= 0 || heads > 65535 || experts <= 0 || experts > 1024 || pairs <= 0)
    return cudaErrorInvalidValue;
  const unsigned blocks = (static_cast<unsigned>(pairs) + 255u) / 256u;
  mark<<<dim3(blocks > 64 ? 64 : blocks, heads), 256, 0, stream>>>(routes, pairs, experts, masks);
  return cudaGetLastError();
}

cudaError_t unpack_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, std::int8_t* output, float* scales,
                      cudaStream_t stream, const std::uint32_t* mask, int rows_per_expert) {
  if (!codes || !relative || !table || !channels || !output || !scales || !rows || rows > 0x7fffffff)
    return cudaErrorInvalidValue;
  if (reinterpret_cast<std::uintptr_t>(output) % alignof(char4)) return cudaErrorInvalidValue;
  if (mask && (rows_per_expert <= 0 || rows % rows_per_expert != 0)) return cudaErrorInvalidValue;
  const unsigned grid = static_cast<unsigned>(rows);
  if (cols == 512) {
    if (mask)
      unpack_rows<512, true>
          <<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales, mask, rows_per_expert);
    else
      unpack_rows<512, false><<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales, nullptr, 0);
  } else if (cols == 2048) {
    if (mask)
      unpack_rows<2048, true>
          <<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales, mask, rows_per_expert);
    else
      unpack_rows<2048, false><<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales, nullptr, 0);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

cudaError_t fused_gemv_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                          const float* channels, std::size_t rows, int cols, const std::int8_t* x, std::int32_t* dots,
                          float* scales, cudaStream_t stream) {
  if (!codes || !relative || !table || !channels || !x || !dots || !scales || !rows || rows > 0x7fffffff)
    return cudaErrorInvalidValue;
  const unsigned grid = static_cast<unsigned>(rows);
  if (cols == 512)
    unpack_rows<512, false, true>
        <<<grid, 128, 0, stream>>>(codes, relative, table, channels, nullptr, scales, nullptr, 0, x, dots);
  else if (cols == 2048)
    unpack_rows<2048, false, true>
        <<<grid, 128, 0, stream>>>(codes, relative, table, channels, nullptr, scales, nullptr, 0, x, dots);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
}
