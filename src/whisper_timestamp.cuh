#pragma once

// Evaluate both timestamp reductions for a row in one device block.
// Masked rows with no finite timestamp score must not select a timestamp.
namespace ctranslate2 {
  namespace {
    __global__ void whisper_timestamp_rows(const __half* scores, const int stride,
                                           const int first, const int last, int* flags) {
      const int row = blockIdx.x;
      const int lane = threadIdx.x;
      const __half* x = scores + size_t(row) * stride;
      __shared__ float text[256];
      __shared__ float stamp[256];
      float a = -INFINITY;
      float b = -INFINITY;
      for (int j = lane; j < first; j += 256)
        a = fmaxf(a, __half2float(x[j]));
      for (int j = first + lane; j <= last; j += 256)
        b = fmaxf(b, __half2float(x[j]));
      text[lane] = a;
      stamp[lane] = b;
      __syncthreads();
      for (int step = 128; step > 0; step /= 2) {
        if (lane < step) {
          text[lane] = fmaxf(text[lane], text[lane + step]);
          stamp[lane] = fmaxf(stamp[lane], stamp[lane + step]);
        }
        __syncthreads();
      }
      const float maximum = stamp[0];
      float sum = 0;
      if (isfinite(maximum))
        for (int j = first + lane; j <= last; j += 256)
          sum += expf(__half2float(x[j]) - maximum);
      __syncthreads();
      stamp[lane] = sum;
      __syncthreads();
      for (int step = 128; step > 0; step /= 2) {
        if (lane < step)
          stamp[lane] += stamp[lane + step];
        __syncthreads();
      }
      if (lane == 0)
        flags[row] = stamp[0] > 0 && logf(stamp[0]) + maximum > text[0];
    }
  }

  void whisper_timestamp_flags(const float16_t* scores, int rows, int stride,
                               int first, int last, int32_t* flags) {
    whisper_timestamp_rows<<<rows, 256, 0, cuda::get_cuda_stream()>>>(
      reinterpret_cast<const __half*>(scores), stride, first, last, flags);
#ifdef CT2_WITH_MUSA
    CUDA_CHECK(musaGetLastError());
#else
    CUDA_CHECK(cudaGetLastError());
#endif
  }
}
