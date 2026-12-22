// Standalone MP31 device check. Compile with mcc -O3 -std=c++17
// --cuda-gpu-arch=mp_31 -I. tests/musa_whisper_attention.mu -lmublas -lmusart.
#include <musa_runtime.h>
#include <musa_fp16.h>
#include <mublas.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>

#define CHECK_STATUS(expr) do {                                             \
  const int status = int(expr);                                             \
  if (status != 0) {                                                        \
    std::fprintf(stderr, "%s failed, status %d at %d\n", #expr, status, __LINE__); \
    std::exit(1);                                                           \
  }                                                                         \
} while (0)

namespace ctranslate2 {
  using float16_t = __half;
  namespace cuda {
    inline musaStream_t get_cuda_stream() { return nullptr; }
  }
}
#define CUDA_CHECK CHECK_STATUS
#include "src_musa/cuda/whisper_attention_gemv.muh"

int main() {
  using namespace ctranslate2;
  mublasHandle_t handle;
  CHECK_STATUS(mublasCreate(&handle));
  constexpr int max_heads = 1536;
  constexpr int max_elements = max_heads * 1500;
  constexpr int guard = 64;
  __half *query, *cache, *out;
  float* reference;
  CHECK_STATUS(musaMalloc(reinterpret_cast<void**>(&query), max_elements * sizeof(__half)));
  CHECK_STATUS(musaMalloc(reinterpret_cast<void**>(&cache), max_elements * 64 * sizeof(__half)));
  CHECK_STATUS(musaMalloc(reinterpret_cast<void**>(&out), (max_elements + guard) * sizeof(__half)));
  CHECK_STATUS(musaMalloc(reinterpret_cast<void**>(&reference), max_elements * sizeof(float)));
  std::vector<__half> src(max_elements), actual(max_elements + guard);
  std::vector<float> gold(max_elements);
  uint32_t seed = 54;
  for (int i = 0; i <= 64; ++i) {
    for (auto& v : src) {
      seed = 1664525u * seed + 1013904223u;
      v = __float2half((int(seed >> 8) - 8388608) * 0x1.p-22f);
    }
    __half* target = i == 64 ? query : cache + i * max_elements;
    CHECK_STATUS(musaMemcpy(target, src.data(), src.size() * sizeof(__half), musaMemcpyHostToDevice));
  }

  long long cases = 0, elements = 0;
  for (int heads : {12, 36, 384, 1536}) {
    for (int length = 1; length <= 225; ++length) {
      const int len = length == 225 ? 1500 : length;
      for (bool scores : {true, false}) {
        const int n = scores ? len : 64;
        const int k = scores ? 64 : len;
        const int count = heads * n;
        const float alpha = scores ? 0.125f : 1.f, beta = 0.f;
        CHECK_STATUS(mublasGemmStridedBatchedEx(
          handle, scores ? MUBLAS_OP_T : MUBLAS_OP_N, MUBLAS_OP_N, n, 1, k,
          &alpha, cache, MUSA_R_16F, 64, 64 * len, query, MUSA_R_16F, k, k,
          &beta, reference, MUSA_R_32F, n, n, heads, MUBLAS_COMPUTE_32F, MUBLAS_GEMM_DEFAULT));
        CHECK_STATUS(musaMemset(out, 0x5a, (count + guard) * sizeof(__half)));
        if (scores)
          musa::launch_whisper_attention<true>(query, cache, out, heads, len);
        else
          musa::launch_whisper_attention<false>(query, cache, out, heads, len);
        CHECK_STATUS(musaDeviceSynchronize());
        CHECK_STATUS(musaMemcpy(gold.data(), reference, count * sizeof(float), musaMemcpyDeviceToHost));
        CHECK_STATUS(musaMemcpy(actual.data(), out, (count + guard) * sizeof(__half), musaMemcpyDeviceToHost));
        int diffs = 0;
        for (int i = 0; i < count; ++i) {
          const __half expected = __float2half_rn(gold[i]);
          if (std::memcmp(&expected, &actual[i], sizeof(__half)) != 0)
            ++diffs;
        }
        for (int i = count; i < count + guard; ++i) {
          uint16_t bits;
          std::memcpy(&bits, &actual[i], sizeof(bits));
          if (bits != 0x5a5a)
            ++diffs;
        }
        if (diffs != 0) {
          std::fprintf(stderr, "heads=%d length=%d scores=%d differences=%d\n",
                       heads, len, int(scores), diffs);
          return 1;
        }
        ++cases;
        elements += count;
      }
    }
    std::printf("heads=%d cases=%lld elements=%lld PASS\n", heads, cases, elements);
  }
  CHECK_STATUS(musaFree(reference));
  CHECK_STATUS(musaFree(out));
  CHECK_STATUS(musaFree(cache));
  CHECK_STATUS(musaFree(query));
  CHECK_STATUS(mublasDestroy(handle));
  return 0;
}
