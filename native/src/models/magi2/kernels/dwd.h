#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace tela::models::magi2::dwd {

cudaError_t render_frame(const float* features, const float* weight, const float* bias, int frame, int lat_t,
                         int lat_h, int lat_w, std::uint8_t* rgb, int* invalid, cudaStream_t stream);

}
