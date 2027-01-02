#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace tela::magi2::qtip {

cudaError_t partition_tiles(const void* tiles, const int* count, int capacity, int block, int groups, void* output,
                            int* counts, cudaStream_t stream);

cudaError_t mark_experts(const std::int32_t* routes, int heads, int pairs, int experts, std::uint32_t* masks,
                         cudaStream_t stream);

cudaError_t row_stats(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, float* steps, float* scales,
                      cudaStream_t stream, const std::uint32_t* mask, int rows_per_expert);

cudaError_t unpack_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, std::int8_t* output, float* scales,
                      cudaStream_t stream, const std::uint32_t* mask = nullptr, int rows_per_expert = 0,
                      float* row_steps = nullptr, bool reuse_steps = false);

// Experimental single vector. Multiply dots by row and activation scales.
cudaError_t fused_gemv_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                          const float* channels, std::size_t rows, int cols, const std::int8_t* x, std::int32_t* dots,
                          float* scales, cudaStream_t stream);
}
