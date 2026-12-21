#include "ctranslate2/ops/median_filter.h"

#include "cuda/helpers.h"

namespace ctranslate2 {
  namespace ops {

    constexpr dim_t num_threads = 256;
    constexpr int kMaxWindow = 129; // supports window widths up to 129 (rank 64)

    template <typename DeviceT>
    __global__ void sliding_median_lastdim_kernel(const DeviceT* input,
                                                  DeviceT* output,
                                                  int rows,
                                                  int depth,
                                                  int width) {
      // Use shared memory for per-thread window arrays to avoid
      // large local memory allocation that can cause issues on MUSA.
      extern __shared__ float shared_windows[];
      float* window = shared_windows + threadIdx.x * width;

      const int tid = blockIdx.x * blockDim.x + threadIdx.x;
      const int total = rows * depth;
      if (tid >= total) return;

      int row = tid / depth;
      int col = tid % depth;
      const int rank = width / 2;

      const int row_offset = row * depth;
      // Reflection gather.
      // NOTE: Use branchless reflection to work around mcc -O2 optimizer
      // incorrectly eliminating conditional branches on negative indices.
      // reflect(x, N) = N-1 - abs(abs(x) % (2*(N-1)) - (N-1))
      for (int k = -rank; k <= rank; ++k) {
        int idx = col + k;
        // Branchless reflection: map idx into [0, depth-1]
        int period = 2 * (depth - 1);
        // First make idx non-negative by adding enough periods
        int pos = ((idx % period) + period) % period;
        // Then reflect: if pos >= depth, mirror back
        int read = (pos < depth) ? pos : (period - pos);
        window[k + rank] = float(input[row_offset + read]);
      }

      // Insertion sort (width is small: <= kMaxWindow, typically < 129).
      for (int i = 1; i < width; ++i) {
        float key = window[i];
        int j = i - 1;
        while (j >= 0 && window[j] > key) {
          window[j + 1] = window[j];
          --j;
        }
        window[j + 1] = key;
      }
      output[tid] = DeviceT(window[rank]);
    }

    template <Device D, typename T>
    void MedianFilter::compute(const StorageView& input,
                              const dim_t axis_size,
                              StorageView& output) const {
      const int depth = static_cast<int>(axis_size);
      const int width = static_cast<int>(_width);
      const int rank = width / 2;

      // Host-side guards and fallbacks. The depth guard must run before
      // input.size() / depth below: a zero-size axis (e.g. Whisper align()
      // with num_frames < 2, halved to 0 by the encoder stride) would make it
      // an integer division by zero — a native crash, not a catchable
      // exception (0xC0000094 on Windows, SIGFPE on Linux).
      if (width <= 1) {
        if (&output != &input)
          output.copy_from(input);
        return;
      }
      if ((width & 1) == 0)
        throw std::invalid_argument("MedianFilter width must be odd");
      if (width > kMaxWindow)
        throw std::invalid_argument("MedianFilter width exceeds supported GPU max (" + std::to_string(kMaxWindow) + ")");
      if (depth <= rank) {
        if (&output != &input)
          output.copy_from(input);
        return;
      }

      const int rows = static_cast<int>(input.size() / depth);
      const int total = rows * depth;
      // Reduce threads per block for large windows to stay within shared memory limits.
      // Shared memory per block = threads_per_block * width * sizeof(float).
      // MTT S5000 shared memory: 163840 bytes (160 KB).
      const int max_shared = 163840;
      int threads_per_block = num_threads;
      while (threads_per_block > 32 &&
             threads_per_block * width * static_cast<int>(sizeof(float)) > max_shared) {
        threads_per_block /= 2;
      }
      const size_t shared_mem_size = threads_per_block * width * sizeof(float);
      int blocks = (total + threads_per_block - 1) / threads_per_block;
      if (blocks > cuda::max_blocks) {
        blocks = cuda::max_blocks;
      }

      using device_t = cuda::device_type<T>;
      const device_t* in_ptr = cuda::device_cast(input.data<T>());
      device_t* out_ptr = cuda::device_cast(output.data<T>());
      sliding_median_lastdim_kernel<device_t><<<blocks, threads_per_block, shared_mem_size, cuda::get_cuda_stream()>>>(
        in_ptr,
        out_ptr,
        rows,
        depth,
        width);
    }

#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    MedianFilter::compute<Device::CUDA, T>(const StorageView& input,    \
                                           const dim_t axis_size,       \
                                           StorageView& output) const;

    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
    DECLARE_IMPL(bfloat16_t)

  }
}
