#include <cuda_runtime.h>
#include "models/magi2/kernels/qtip.h"
#include "models/magi2/kernels/qtip_plan.h"

#include "qtip.h"
#include <algorithm>

#include <iostream>
#include <vector>

namespace {
void checked(cudaError_t status) {
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
struct Buffer {
  T* ptr = nullptr;
  explicit Buffer(int count) { checked(cudaMallocManaged(&ptr, count * sizeof(T))); }
  ~Buffer() { cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

void verify_partition() {
  using namespace tela::magi2::qtip;
  constexpr int capacity = 515;
  Buffer<Tile> source(capacity), dest(8 * capacity);
  Buffer<int> count(1), sizes(8);
  for (int i = 0; i < capacity; ++i) source.ptr[i] = {(i * 37) % 256, i, i + 1, -1};
  for (const int block : {32, 64, 128, 256}) {
    for (const int n : {capacity, 0, 1, 257}) {
      *count.ptr = n;
      checked(partition_tiles(source.ptr, count.ptr, capacity, block, 256 / block, dest.ptr, sizes.ptr, nullptr));
      checked(cudaDeviceSynchronize());
      std::vector<int> seen(n);
      for (int g = 0; g < 256 / block; ++g) {
        if (sizes.ptr[g] < 0 || sizes.ptr[g] > n) throw std::runtime_error("bad tile count");
        for (int j = 0; j < sizes.ptr[g]; ++j) {
          auto tile = dest.ptr[g * capacity + j];
          const int i = tile.pair_begin;
          if (i < 0 || i >= n || seen[i]++ || tile.expert < 0 || tile.expert >= block ||
              tile.expert + g * block != source.ptr[i].expert || tile.pairs != i + 1 || tile.pad != -1)
            throw std::runtime_error("partition mismatch");
        }
      }
      if (std::find(seen.begin(), seen.end(), 0) != seen.end()) throw std::runtime_error("missing tile");
    }
  }
}

void verify(int cols) {
  constexpr int rows = 256;
  const int stride = cols / 4;
  Buffer<std::uint8_t> data(rows * stride), rel(rows * cols / 64);
  Buffer<float> channel(rows), lut(2048), scale(rows);
  Buffer<std::int8_t> output(rows * cols);
  for (int i = 0; i < 2048; ++i) lut.ptr[i] = (i - 1024) / 256.f;
  for (int i = 0; i < rows; ++i) channel.ptr[i] = (i + 1) / 256.f;
  for (int i = 0; i < rows * stride; ++i) data.ptr[i] = (i * 37 + i / stride) & 255;
  for (int i = 0; i < rows * cols / 64; ++i) rel.ptr[i] = (i % 127) | ((i & 1) << 7);
  std::fill_n(rel.ptr, cols / 64, 0);
  if (tela::magi2::qtip::unpack_i8(data.ptr, rel.ptr, lut.ptr, channel.ptr, 1, cols, output.ptr + 1, scale.ptr,
                                   nullptr) != cudaErrorInvalidValue)
    throw std::runtime_error("misaligned QTIP store accepted");
  checked(tela::magi2::qtip::unpack_i8(data.ptr, rel.ptr, lut.ptr, channel.ptr, rows, cols, output.ptr, scale.ptr,
                                       nullptr));
  checked(cudaDeviceSynchronize());
  std::vector<float> reference(cols);
  for (int i = 0; i < rows; ++i) {
    qtip::decode_row({data.ptr + i * stride, static_cast<std::size_t>(stride)},
                     {rel.ptr + i * cols / 64, static_cast<std::size_t>(cols / 64)}, 1.f, {lut.ptr, 2048}, reference);
    const float step = qtip::row_step(reference);
    const float expected = step * channel.ptr[i];
    if (!std::isfinite(scale.ptr[i]) || std::abs(scale.ptr[i] - expected) > std::abs(expected) * 1.e-6f)
      throw std::runtime_error("CUDA QTIP scale mismatch");
    for (int j = 0; j < cols; ++j)
      if (output.ptr[i * cols + j] != std::nearbyint(reference[j] / step))
        throw std::runtime_error("CUDA QTIP INT8 mismatch");
  }
  const std::vector<float> scales(scale.ptr, scale.ptr + rows);
  const std::vector<std::int8_t> full(output.ptr, output.ptr + rows * cols);
  Buffer<std::int8_t> x(cols);
  Buffer<std::int32_t> dots(rows), routes(2 * 513);
  Buffer<std::uint32_t> masks(16);
  std::fill_n(masks.ptr, 16, 0);
  for (int j = 0; j < cols; ++j) x.ptr[j] = (j * 73) % 256 - 128;
  for (int j = 0; j < 513; ++j) {
    routes.ptr[j] = j == 512 ? 255 : j == 256 ? 32 : j == 0 ? 0 : 31;
    routes.ptr[513 + j] = 1;
  }
  checked(tela::magi2::qtip::mark_experts(routes.ptr, 2, 513, 256, masks.ptr, nullptr));
  checked(tela::magi2::qtip::fused_gemv_i8(data.ptr, rel.ptr, lut.ptr, channel.ptr, rows, cols, x.ptr, dots.ptr,
                                           scale.ptr, nullptr));
  checked(cudaDeviceSynchronize());
  for (int i = 0; i < rows; ++i) {
    int sum = 0;
    for (int j = 0; j < cols; ++j) sum += full[i * cols + j] * x.ptr[j];
    if (sum != dots.ptr[i] || scales[i] != scale.ptr[i]) throw std::runtime_error("fused GEMV mismatch");
    if (((masks.ptr[8 + i / 32] >> (i % 32)) & 1u) != (i == 1)) throw std::runtime_error("head mask mismatch");
  }
  std::fill_n(output.ptr, rows * cols, -128);
  std::fill_n(scale.ptr, rows, -1.f);
  checked(tela::magi2::qtip::unpack_i8(data.ptr, rel.ptr, lut.ptr, channel.ptr, rows, cols, output.ptr, scale.ptr,
                                       nullptr, masks.ptr, 1));
  checked(cudaDeviceSynchronize());
  for (int i = 0; i < rows; ++i) {
    const bool hit = i == 0 || i == 31 || i == 32 || i == 255;
    if (scale.ptr[i] != (hit ? scales[i] : -1.f)) throw std::runtime_error("selective scale mismatch");
    for (int j = i * cols; j < (i + 1) * cols; ++j)
      if (output.ptr[j] != (hit ? full[j] : -128)) throw std::runtime_error("selective row mismatch");
  }
  Buffer<float> steps(rows);
  cudaStream_t stream{};
  cudaGraph_t graph{};
  cudaGraphExec_t exec{};
  checked(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
  checked(cudaMemsetAsync(masks.ptr, 0, 8 * sizeof(unsigned), stream));
  checked(tela::magi2::qtip::mark_experts(routes.ptr, 1, 513, 256, masks.ptr, stream));
  for (const bool reuse : {false, true}) {
    checked(cudaMemsetAsync(output.ptr, 0x80, rows * cols, stream));
    for (int i = 0; i < rows; i += 32)
      checked(tela::magi2::qtip::unpack_i8(data.ptr + i * stride, rel.ptr + i * cols / 64, lut.ptr, channel.ptr + i, 32,
                                           cols, output.ptr + i * cols, scale.ptr + i, stream, masks.ptr + i / 32, 1,
                                           steps.ptr + i, reuse));
  }
  checked(cudaStreamEndCapture(stream, &graph));
  checked(cudaGraphInstantiateWithFlags(&exec, graph, 0));
  for (int last : {255, 63, 64, 127}) {
    routes.ptr[512] = last;
    std::fill_n(scale.ptr, rows, -1.f);
    std::fill_n(steps.ptr, rows, 0.f);
    checked(cudaGraphLaunch(exec, stream));
    checked(cudaStreamSynchronize(stream));
    for (int i = 0; i < rows; ++i) {
      const bool hit = i == 0 || i == 31 || i == 32 || i == last;
      if (scale.ptr[i] != (hit ? scales[i] : -1.f)) throw std::runtime_error("row step scale mismatch");
      for (int j = i * cols; j < (i + 1) * cols; ++j)
        if (output.ptr[j] != (hit ? full[j] : -128)) throw std::runtime_error("row step code mismatch");
    }
  }
  checked(cudaGraphExecDestroy(exec));
  checked(cudaGraphDestroy(graph));
  checked(cudaStreamDestroy(stream));
  rel.ptr[0] = 127;
  checked(
      tela::magi2::qtip::unpack_i8(data.ptr, rel.ptr, lut.ptr, channel.ptr, 1, cols, output.ptr, scale.ptr, nullptr));
  checked(cudaDeviceSynchronize());
  if (!std::isnan(scale.ptr[0]) || !std::all_of(output.ptr, output.ptr + cols, [](auto x) { return x == 0; }))
    throw std::runtime_error("QTIP invalid scale was not marked");
  std::cout << "CUDA parity OK: " << rows << " x " << cols << '\n';
}
}

int main() try {
  verify_partition();
  verify(512);
  verify(2048);
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
