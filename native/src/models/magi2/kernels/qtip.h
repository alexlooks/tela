#pragma once

#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace tela::magi2::qtip {

cudaError_t unpack_i8(const std::uint8_t* codes, const std::uint8_t* relative, const float* table,
                      const float* channels, std::size_t rows, int cols, std::int8_t* output, float* scales,
                      cudaStream_t stream);

}
