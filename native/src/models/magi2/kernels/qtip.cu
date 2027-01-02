#include "models/magi2/kernels/qtip.h"
#include "models/magi2/kernels/qtip_plan.h"
#include "models/magi2/kernels/qtip_pair.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

namespace tela::magi2::qtip {
namespace {

__global__ void partition(const char* tiles, const int* count, int capacity, int block, int groups, char* output,
                          int* counts) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= capacity || i >= *count) return;
  Tile tile;
  memcpy(&tile, tiles + i * sizeof(Tile), sizeof(Tile));
  if (tile.expert < 0 || tile.expert >= groups * block) return;
  const int g = localize(tile, block);
  const auto slot = std::size_t(g) * capacity + atomicAdd(counts + g, 1);
  memcpy(output + slot * sizeof(Tile), &tile, sizeof(Tile));
}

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

template <int Cols, bool Select, bool Dot = false, bool Reuse = false, bool Stats = false>
__global__ void unpack_rows(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                            const float* channels, std::int8_t* output, float* scales, const std::uint32_t* mask,
                            unsigned rows_per_expert, const std::int8_t* x = nullptr, std::int32_t* dots = nullptr,
                            float* row_steps = nullptr) {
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
      if constexpr (!Reuse) {
        invalid |= (__float_as_uint(values[n][k]) & 0x7f800000u) == 0x7f800000u;
        peak = fmaxf(peak, fabsf(values[n][k]));
      }
    }
  }
  float step;
  if constexpr (Reuse) {
    step = row_steps[row];
    invalid = step == 0.f;
  } else {
#pragma unroll
    for (int delta = 16; delta; delta >>= 1) peak = fmaxf(peak, __shfl_down_sync(0xffffffffu, peak, delta));
    if ((tid & 31) == 0) maxima[tid / 32] = peak;
    invalid = __syncthreads_or(invalid);
    step = invalid ? 0.f : fmaxf(fmaxf(maxima[0], maxima[1]), fmaxf(maxima[2], maxima[3])) / 127.f;
    if (row_steps && tid == 0) row_steps[row] = step;
  }
  if constexpr (Stats) {
    if (!tid) scales[row] = invalid ? __uint_as_float(0x7fc00000u) : step * channels[row];
    return;
  }
  if (invalid) {
    if (tid == 0) scales[row] = __uint_as_float(0x7fc00000u);
    if constexpr (Dot) {
      if (!tid) dots[row] = 0;
    } else
      for (int k = tid; k < Cols; k += threads) output[row * Cols + k] = 0;
    return;
  }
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

cudaError_t partition_tiles(const void* tiles, const int* count, int capacity, int block, int groups, void* output,
                            int* counts, cudaStream_t stream) {
  if (!tiles || !count || !output || !counts || capacity <= 0 || block <= 0 || block > 256 || groups <= 0 || groups > 8)
    return cudaErrorInvalidValue;
  auto status = cudaMemsetAsync(counts, 0, sizeof(int) * groups, stream);
  if (status != cudaSuccess) return status;
  partition<<<(unsigned(capacity) + 255) / 256, 256, 0, stream>>>(static_cast<const char*>(tiles), count, capacity,
                                                                  block, groups, static_cast<char*>(output), counts);
  return cudaGetLastError();
}

cudaError_t mark_experts(const std::int32_t* routes, int heads, int pairs, int experts, std::uint32_t* masks,
                         cudaStream_t stream) {
  if (!routes || !masks || heads <= 0 || heads > 65535 || experts <= 0 || experts > 1024 || pairs <= 0)
    return cudaErrorInvalidValue;
  const unsigned blocks = (static_cast<unsigned>(pairs) + 255u) / 256u;
  mark<<<dim3(blocks > 64 ? 64 : blocks, heads), 256, 0, stream>>>(routes, pairs, experts, masks);
  return cudaGetLastError();
}

cudaError_t row_stats(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, float* steps, float* scales,
                      cudaStream_t stream, const std::uint32_t* mask, int rows_per_expert) {
  if (!codes || !relative || !table || !channels || !steps || !scales || !rows || rows > 0x7fffffff ||
      rows_per_expert < 1 || rows % rows_per_expert)
    return cudaErrorInvalidValue;
  auto launch = [&]<int Cols, bool Select>() {
    unpack_rows<Cols, Select, false, false, true><<<static_cast<unsigned>(rows), 128, 0, stream>>>(
        codes, relative, table, channels, nullptr, scales, mask, rows_per_expert, nullptr, nullptr, steps);
  };
  if (cols == 512) {
    if (mask)
      launch.operator()<512, true>();
    else
      launch.operator()<512, false>();
  } else if (cols == 2048) {
    if (mask)
      launch.operator()<2048, true>();
    else
      launch.operator()<2048, false>();
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

cudaError_t unpack_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, std::int8_t* output, float* scales,
                      cudaStream_t stream, const std::uint32_t* mask, int rows_per_expert, float* row_steps,
                      bool reuse_steps) {
  if (reuse_steps && !row_steps) return cudaErrorInvalidValue;
  if (!codes || !relative || !table || !channels || !output || !scales || !rows || rows > 0x7fffffff)
    return cudaErrorInvalidValue;
  if (reinterpret_cast<std::uintptr_t>(output) % alignof(char4)) return cudaErrorInvalidValue;
  if (mask && (rows_per_expert <= 0 || rows % rows_per_expert != 0)) return cudaErrorInvalidValue;
  const unsigned grid = static_cast<unsigned>(rows);
  auto launch = [&]<int Cols, bool Select>() {
    if (reuse_steps)
      unpack_rows<Cols, Select, false, true><<<grid, 128, 0, stream>>>(
          codes, relative, table, channels, output, scales, mask, rows_per_expert, nullptr, nullptr, row_steps);
    else
      unpack_rows<Cols, Select><<<grid, 128, 0, stream>>>(codes, relative, table, channels, output, scales, mask,
                                                          rows_per_expert, nullptr, nullptr, row_steps);
  };
  if (cols == 512) {
    if (mask)
      launch.operator()<512, true>();
    else
      launch.operator()<512, false>();
  } else if (cols == 2048) {
    if (mask)
      launch.operator()<2048, true>();
    else
      launch.operator()<2048, false>();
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
