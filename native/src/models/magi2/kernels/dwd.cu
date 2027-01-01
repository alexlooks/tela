#include "models/magi2/kernels/dwd.h"
#include "models/magi2/kernels/dwd_pixel.h"

#include <cuda_runtime.h>
#include <climits>

namespace tela::models::magi2::dwd {
namespace {

__global__ void render(const float* features, const float* weight, const float* bias, int frame, int h, int w,
                       int bytes, std::uint8_t* rgb, int* invalid) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= bytes) return;
  const float v = predict(locate(frame, h, w, i), features, weight, bias);
  if ((__float_as_uint(v) & 0x7f800000u) == 0x7f800000u) {
    rgb[i] = 0;
    atomicExch(invalid, 1);
    return;
  }
  rgb[i] = static_cast<std::uint8_t>(__float2int_rn((fminf(1.f, fmaxf(-1.f, v)) + 1.f) * 127.5f));
}

}

cudaError_t render_frame(const float* features, const float* weight, const float* bias, int frame, int lat_t,
                         int lat_h, int lat_w, std::uint8_t* rgb, int* invalid, cudaStream_t stream) {
  if (!features || !weight || !bias || !rgb || !invalid || lat_t < 1 || lat_h < 1 || lat_w < 1 ||
      frame < 0 || frame > (lat_t - 1LL) * k_stride || lat_h > INT_MAX / k_patch / lat_w)
    return cudaErrorInvalidValue;
  const int bytes = lat_h * lat_w * k_patch;
  render<<<(bytes + 255u) / 256u, 256, 0, stream>>>(features, weight, bias, frame, lat_h, lat_w, bytes, rgb, invalid);
  return cudaGetLastError();
}

}
