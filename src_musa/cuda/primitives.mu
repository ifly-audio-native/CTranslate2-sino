#include <cstdio>
#include <atomic>
#include <sys/syscall.h>
#include <unistd.h>
#include <pthread.h>
#include "ctranslate2/ops/gemm.h"
#include "ctranslate2/primitives.h"
#include "ctranslate2/storage_view.h"

#ifdef CT2_USE_HIP
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <thrust/extrema.h>
#define musaMemcpyAsync hipMemcpyAsync
#define musaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define musaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define musaMemcpyHostToDevice hipMemcpyHostToDevice
#define cublasSgemm hipblasSgemm
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32I HIPBLAS_COMPUTE_32I
#define MUSA_R_16F HIP_R_16F
#define MUSA_R_16BF HIP_R_16BF
#define MUSA_R_32F HIP_R_32F
#define MUSA_R_8I HIP_R_8I
#define MUSA_R_32I HIP_R_32I
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#else
#include <musa_runtime.h>
#include <mublas.h>
#endif
#include <thrust/device_ptr.h>

#include "cuda/helpers.h"
#ifdef CT2_MUSA_WHISPER_MP31
#  include "whisper_fast_path.h"
#  include "whisper_attention_gemv.muh"
#endif
#include "type_dispatch.h"

namespace ctranslate2 {

  template<>
  template <typename T>
  T primitives<Device::CUDA>::at(const T* x, dim_t index) {
    T val = T();
    cross_device_primitives<Device::CUDA, Device::CPU>::copy(x + index, &val, 1);
    return val;
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::fill(T* x, T a, dim_t size) {
    THRUST_CALL(thrust::fill, x, x + size, a);
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::strided_fill(T* x, T a, dim_t inc_x, dim_t size) {
    auto it = thrust::make_permutation_iterator(
      x, thrust::make_transform_iterator(thrust::counting_iterator<cuda::index_t>(0),
                                         thrust::placeholders::_1 * inc_x));
    THRUST_CALL(thrust::fill, it, it + size, a);
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::indexed_fill(T* x, T a, const int32_t* indices, dim_t num_indices) {
    auto element_it = thrust::device_pointer_cast(cuda::device_cast(x));
    auto index_it = thrust::device_pointer_cast(indices);
    auto it = thrust::make_permutation_iterator(element_it, index_it);
    THRUST_CALL(thrust::fill, it, it + num_indices, cuda::device_type<T>(a));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::copy(const T* x, T* y, dim_t size) {
    CUDA_CHECK(musaMemcpyAsync(y, x, size * sizeof (T),
                               musaMemcpyDeviceToDevice, cuda::get_cuda_stream()));
  }

  template<>
  template <typename U, typename V>
  void primitives<Device::CUDA>::convert(const U* x, V* y, dim_t size) {
    THRUST_CALL(thrust::copy, cuda::device_cast(x), cuda::device_cast(x) + size, cuda::device_cast(y));
  }

  template void primitives<Device::CUDA>::convert(const float*, bfloat16_t*, dim_t);
  template void primitives<Device::CUDA>::convert(const bfloat16_t*, float*, dim_t);

  struct fp16_to_float { __host__ __device__ float operator()(__half x) const { return float(x); } };
  struct float_to_fp16 { __host__ __device__ __half operator()(float x) const { return __half(x); } };
  struct convert_via_float { template <typename T> __host__ __device__ float operator()(T x) const { return float(x); } };

  template<>
  template<>
  void primitives<Device::CUDA>::convert(const float16_t* x, float* y, dim_t size) {
    cuda::unary_transform(x, y, size, fp16_to_float());
  }

  template<>
  template<>
  void primitives<Device::CUDA>::convert(const float* x, float16_t* y, dim_t size) {
    // Keep the element count passed to the MUSA Thrust helper representable.
    if (size > std::numeric_limits<int32_t>::max()) {
      constexpr dim_t max_chunk = dim_t(1) << 28;
      for (dim_t offset = 0; offset < size; offset += max_chunk)
        cuda::unary_transform(x + offset, y + offset, std::min(size - offset, max_chunk), float_to_fp16());
    } else {
      cuda::unary_transform(x, y, size, float_to_fp16());
    }
  }

  template<>
  template<>
  void primitives<Device::CUDA>::convert(const float16_t* x, bfloat16_t* y, dim_t size) {
    cuda::unary_transform(x, y, size, convert_via_float());
  }

  template<>
  template<>
  void primitives<Device::CUDA>::convert(const bfloat16_t* x, float16_t* y, dim_t size) {
    cuda::unary_transform(x, y, size, convert_via_float());
  }

  template<>
  template <typename T>
  T primitives<Device::CUDA>::sum(const T* array, dim_t size) {
    return T(THRUST_CALL(thrust::reduce,
                         cuda::device_cast(array),
                         cuda::device_cast(array) + size,
                         cuda::device_type<T>(),
                         cuda::plus<cuda::device_type<T>>()));
  }

  template<>
  template <typename T>
  dim_t primitives<Device::CUDA>::max_element(const T* array, dim_t size) {
    const auto* max = THRUST_CALL(thrust::max_element,
                                  cuda::device_cast(array),
                                  cuda::device_cast(array) + size,
                                  cuda::maximum<cuda::device_type<T>>());
    return static_cast<dim_t>(max - cuda::device_cast(array));
  }

  template<>
  template <typename T>
  T primitives<Device::CUDA>::max(const T* array, dim_t size) {
    return T(THRUST_CALL(thrust::reduce,
                         cuda::device_cast(array),
                         cuda::device_cast(array) + size,
                         cuda::device_type<T>(std::numeric_limits<T>::lowest()),
                         cuda::maximum<cuda::device_type<T>>()));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::add(T a, const T* x, T* y, dim_t size) {
    using DeviceT = cuda::device_type<T>;
    cuda::unary_transform(x, y, size, cuda::bind_right<cuda::plus, DeviceT>(DeviceT(a)));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::add(const T* a, const T* b, T* c, dim_t size) {
    cuda::binary_transform(a, b, c, size, cuda::plus<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::add_batch_broadcast(const T* a, const T* b, T* c,
                                                     dim_t a_size, dim_t b_size) {
    cuda::binary_transform(a, b, c, b_size,
                           cuda::plus<cuda::device_type<T>>(),
                           cuda::repeat_vec<cuda::index_t>(a_size));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::add_depth_broadcast(const T* a, const T* b, T* c,
                                                     dim_t a_size, dim_t b_size) {
    cuda::binary_transform(a, b, c, b_size,
                           cuda::plus<cuda::device_type<T>>(),
                           cuda::repeat_vec_depth<cuda::index_t>(b_size / a_size));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::add_block_broadcast(const T* a, const T* b, T* c,
                                                     dim_t block, dim_t a_size, dim_t b_size) {
    cuda::binary_transform(a, b, c, b_size,
                           cuda::plus<cuda::device_type<T>>(),
                           cuda::repeat_vec_block<cuda::index_t>(block, a_size));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::sub(const T* a, const T* b, T* c, dim_t size) {
    cuda::binary_transform(a, b, c, size, cuda::minus<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::min(T a, const T* x, T* y, dim_t size) {
    using DeviceT = cuda::device_type<T>;
    cuda::unary_transform(x, y, size, cuda::bind_right<cuda::minimum, DeviceT>(DeviceT(a)));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::min(const T* a, const T* b, T* c, dim_t size) {
    cuda::binary_transform(a, b, c, size, cuda::minimum<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::max(T a, const T* x, T* y, dim_t size) {
    using DeviceT = cuda::device_type<T>;
    cuda::unary_transform(x, y, size, cuda::bind_right<cuda::maximum, DeviceT>(DeviceT(a)));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::max(const T* a, const T* b, T* c, dim_t size) {
    cuda::binary_transform(a, b, c, size, cuda::maximum<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::mul(T a, const T* x, T* y, dim_t size) {
    using DeviceT = cuda::device_type<T>;
    cuda::unary_transform(x, y, size, cuda::bind_right<cuda::multiplies, DeviceT>(DeviceT(a)));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::mul(const T* a, const T* b, T* c, dim_t size) {
    cuda::binary_transform(a, b, c, size, cuda::multiplies<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::mul_batch_broadcast(const T* a, const T* b, T* c,
                                                     dim_t a_size, dim_t b_size) {
    cuda::binary_transform(a, b, c, b_size,
                           cuda::multiplies<cuda::device_type<T>>(),
                           cuda::repeat_vec<cuda::index_t>(a_size));
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::relu(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::relu_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::gelu(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::gelu_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::gelu_tanh(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::gelu_tanh_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::gelu_sigmoid(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::gelu_sigmoid_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::sigmoid(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::sigmoid_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::swish(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::swish_func<cuda::device_type<T>>());
  }

  template <typename T>
  struct perm_indices_2d {
    T _rows, _cols;
    perm_indices_2d(T rows, T cols)
      : _rows(rows)
      , _cols(cols) {
    }
    __host__ __device__
    T operator()(const T i) const {
      const T i0 = i / _rows;
      const T i1 = i % _rows;
      return i1 * _cols + i0;
    }
  };

  template <typename T>
  __global__ void penalize_previous_tokens_kernel(T* scores,
                                                  const T* previous_scores,
                                                  const int32_t* previous_ids,
                                                  float penalty,
                                                  cuda::index_t batch_size,
                                                  cuda::index_t length,
                                                  cuda::index_t vocabulary_size) {
    for (cuda::index_t i = blockIdx.x * blockDim.x + threadIdx.x;
         i < batch_size * length;
         i += blockDim.x * gridDim.x) {
      const cuda::index_t write_index = (i / length) * vocabulary_size + previous_ids[i];
      const float score = previous_scores[i];
      scores[write_index] = (score < 0.f ? score * penalty : score / penalty);
    }
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::penalize_previous_tokens(T* scores,
                                                          const T* previous_scores,
                                                          const int32_t* previous_ids,
                                                          T penalty,
                                                          dim_t batch_size,
                                                          dim_t length,
                                                          dim_t vocabulary_size) {
    dim3 block(32);
    dim3 grid((batch_size * length + block.x - 1) / block.x);
    penalize_previous_tokens_kernel<<<grid, block, 0, cuda::get_cuda_stream()>>>(
      cuda::device_cast(scores),
      cuda::device_cast(previous_scores),
      previous_ids,
      penalty,
      batch_size,
      length,
      vocabulary_size);
  }

  __global__ void prepare_length_mask_kernel(const int32_t* lengths,
                                             cuda::index_t num_heads,
                                             cuda::index_t num_queries,
                                             bool mask_future,
                                             bool multi_query,
                                             int32_t* mask) {
    const auto length = lengths[blockIdx.x];
    mask += blockIdx.x * num_heads * num_queries;
    for (cuda::index_t i = threadIdx.x; i < num_heads * num_queries; i += blockDim.x)
      mask[i] = (mask_future
                 ? min(length, int32_t((multi_query ? i / num_heads : i % num_queries) + 1))
                 : length);
  }

  template<>
  void primitives<Device::CUDA>::prepare_length_mask(const int32_t* lengths,
                                                     dim_t batch_size,
                                                     dim_t num_heads,
                                                     dim_t num_queries,
                                                     bool mask_future,
                                                     bool multi_query,
                                                     int32_t* mask) {
    const dim_t blocks = std::min(batch_size, cuda::max_blocks);
    const dim_t threads = std::min(num_heads * num_queries, cuda::max_threads);
    prepare_length_mask_kernel<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(lengths,
                                                                                num_heads,
                                                                                num_queries,
                                                                                mask_future,
                                                                                multi_query,
                                                                                mask);
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::transpose_2d(const T* a, const dim_t* dims, T* b) {
    cuda::permute(a, b, dims[0] * dims[1], perm_indices_2d<cuda::index_t>(dims[0], dims[1]));
  }

  template <typename T>
  struct perm_indices_3d {
    T _a_ps0, _a_ps1, _a_ps2; // Permuted strides of the original array.
    T _b_d0, _b_d1, _b_d2;    // Dimension of the permutated array.
    T _b_s0, _b_s1, _b_s2;    // Strides of the permutated array.
    perm_indices_3d(const dim_t* dims, const dim_t* perm) {
      const dim_t a_stride[3] = {dims[1] * dims[2], dims[2], 1};
      _a_ps0 = a_stride[perm[0]];
      _a_ps1 = a_stride[perm[1]];
      _a_ps2 = a_stride[perm[2]];
      _b_d0 = dims[perm[0]];
      _b_d1 = dims[perm[1]];
      _b_d2 = dims[perm[2]];
      _b_s0 = _b_d1 * _b_d2;
      _b_s1 = _b_d2;
      _b_s2 = 1;
    }
    __host__ __device__
    T operator()(const T i) const {
      const T i0 = i / _b_s0;
      const T i1 = i / _b_s1 % _b_d1;
      const T i2 = i % _b_d2;
      return i0 * _a_ps0 + i1 * _a_ps1 + i2 * _a_ps2;
    }
  };

  template<>
  template <typename T>
  void primitives<Device::CUDA>::transpose_3d(const T* a,
                                              const dim_t* dims,
                                              const dim_t* perm,
                                              T* b) {
    cuda::permute(a, b, dims[0] * dims[1] * dims[2], perm_indices_3d<cuda::index_t>(dims, perm));
  }

  template <typename T>
  struct perm_indices_4d {
    T _a_ps0, _a_ps1, _a_ps2, _a_ps3; // Permuted strides of the original array.
    T _b_d0, _b_d1, _b_d2, _b_d3;    // Dimension of the permutated array.
    T _b_s0, _b_s1, _b_s2, _b_s3;    // Strides of the permutated array.
    perm_indices_4d(const dim_t* dims, const dim_t* perm) {
      const dim_t a_stride[4] = {dims[1] * dims[2] * dims[3], dims[2] * dims[3], dims[3], 1};
      _a_ps0 = a_stride[perm[0]];
      _a_ps1 = a_stride[perm[1]];
      _a_ps2 = a_stride[perm[2]];
      _a_ps3 = a_stride[perm[3]];
      _b_d0 = dims[perm[0]];
      _b_d1 = dims[perm[1]];
      _b_d2 = dims[perm[2]];
      _b_d3 = dims[perm[3]];
      _b_s0 = _b_d1 * _b_d2 * _b_d3;
      _b_s1 = _b_d2 * _b_d3;
      _b_s2 = _b_d3;
      _b_s3 = 1;
    }
    __host__ __device__
    T operator()(const T i) const {
      const T i0 = i / _b_s0;
      const T i1 = i / _b_s1 % _b_d1;
      const T i2 = i / _b_s2 % _b_d2;
      const T i3 = i % _b_d3;
      return i0 * _a_ps0 + i1 * _a_ps1 + i2 * _a_ps2 + i3 * _a_ps3;
    }
  };

  template <typename T>
  __global__ void transpose_0213(const T* in,
                                 const cuda::index_t cols,
                                 const cuda::index_t stride1,
                                 const cuda::index_t stride2,
                                 T* out) {
    const cuda::index_t stride = stride1 * stride2;
    const cuda::index_t j = blockIdx.x;
    const cuda::index_t z = j / stride;
    const cuda::index_t y = (j % stride) / stride1;
    const cuda::index_t x = (j % stride) % stride1;
    const cuda::index_t j2 = z * stride + x * stride2 + y;

    const T* row_in = in + j2 * cols;
    T* row_out = out + j * cols;

    for (cuda::index_t i = threadIdx.x; i < cols; i += blockDim.x) {
      row_out[i] = row_in[i];
    }
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::transpose_4d(const T* a,
                                              const dim_t* dims,
                                              const dim_t* perm,
                                              T* b) {
    if (perm[0] == 0 && perm[1] == 2 && perm[2] == 1 && perm[3] == 3) {
      // Optimize the permutation used in multi-head attention.
      const dim_t rows = dims[0] * dims[1] * dims[2];
      const dim_t blocks = std::min(rows, cuda::max_blocks);

      if ((dims[3] * sizeof (T)) % sizeof(uint4) == 0) {
        const dim_t cols = (dims[3] * sizeof (T)) / sizeof (uint4);
        const dim_t threads = std::min(cols, cuda::max_threads);
        transpose_0213<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
          reinterpret_cast<const uint4*>(a),
          cols,
          dims[1],
          dims[2],
          reinterpret_cast<uint4*>(b));

      } else {
        const dim_t cols = dims[3];
        const dim_t threads = std::min(cols, cuda::max_threads);
        transpose_0213<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(a,
                                                                        cols,
                                                                        dims[1],
                                                                        dims[2],
                                                                        b);
      }

      return;
    }

    cuda::permute(a, b, dims[0] * dims[1] * dims[2] * dims[3],
                  perm_indices_4d<cuda::index_t>(dims, perm));
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm(bool, bool,
                                      bool transpose_a, bool transpose_b,
                                      dim_t m, dim_t n, dim_t k,
                                      float alpha,
                                      const float* a, dim_t lda,
                                      const float* b, dim_t ldb,
                                      float beta,
                                      float* c, dim_t ldc,
                                      const float*) {
    // cuBLAS assumes column-major storage, so swap a and b accordingly.
    CUBLAS_CHECK(cublasSgemm(cuda::get_cublas_handle(),
                             transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                             transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                             n, m, k,
                             &alpha,
                             b, ldb,
                             a, lda,
                             &beta,
                             c, ldc));
  }

  // y = alpha * (W . x) + beta * y for single-vector fp16 GEMM: one of the
  // operand dims is 1, so the GEMM is a matrix-vector product. One warp per
  // output row; lanes stride the k dimension so consecutive lanes
  // read consecutive halves (coalesced) and the dot product is reduced with
  // shuffle downs. Accumulation is fp32, matching the compute type of the
  // MUBLAS compatibility path. MUBLAS always dispatches its 384x256 tile
  // kernel regardless of the vector dim and reaches only 80-320 GB/s; this
  // kernel family reaches 540-960 GB/s (up to 3x faster). The scalar variant
  // is the fallback for k not divisible by 8 or unaligned bases.
  __global__ void fp16_gemv_kernel(const __half* __restrict__ a,
                                   const __half* __restrict__ x,
                                   __half* __restrict__ y,
                                   int m, int k, float alpha, float beta,
                                   const __half* __restrict__ bias,
                                   const __half* __restrict__ residual, int gelu) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= m) return;
    const int lane = threadIdx.x & 31;
    const __half* arow = a + (size_t)row * k;
    float acc = 0.f;
    for (int i = lane; i < k; i += 32)
      acc += __half2float(arow[i]) * __half2float(x[i]);
    #pragma unroll
    for (int off = 16; off; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      float r = alpha * acc;
      if (bias) r += __half2float(bias[row]);
      if (residual) r += __half2float(residual[row]);
      if (beta != 0.f) r += beta * __half2float(y[row]);
      if (gelu) r = 0.5f * r * (1.f + erff(0.7071067811865475f * r));
      y[row] = __float2half(r);
    }
  }

  // Vectorized variant: each lane consumes 8 halves (one 16B uint4) of the
  // row and of x per iteration, so every load is a 128-bit transaction, and
  // converts pairs with __half22float2 — the scalar conversion path caps
  // around 600 GB/s, the paired one reaches the memory floor. Four
  // independent accumulators hide the FMA latency. Requires k % 8 == 0 and
  // 16-byte-aligned base pointers (checked at the call site).
  __global__ void fp16_gemv_kernel_v8(const __half* __restrict__ a,
                                      const __half* __restrict__ x,
                                      __half* __restrict__ y,
                                      int m, int k, float alpha, float beta,
                                      const __half* __restrict__ bias,
                                      const __half* __restrict__ residual, int gelu) {
    const int warps_per_block = blockDim.x / 32;
    const int row = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    if (row >= m) return;
    const int lane = threadIdx.x & 31;
    const uint4* arow = reinterpret_cast<const uint4*>(a + (size_t)row * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const int kv = k / 8;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int i = lane; i < kv; i += 32) {
      const uint4 wa = arow[i], wx = xv[i];
      const __half2* pa = reinterpret_cast<const __half2*>(&wa);
      const __half2* px = reinterpret_cast<const __half2*>(&wx);
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 fa = __half22float2(pa[j]);
        const float2 fx = __half22float2(px[j]);
        const float p0 = fa.x * fx.x, p1 = fa.y * fx.y;
        if (j & 1) { acc2 += p0; acc3 += p1; }
        else       { acc0 += p0; acc1 += p1; }
      }
    }
    float acc = (acc0 + acc1) + (acc2 + acc3);
    #pragma unroll
    for (int off = 16; off; off >>= 1)
      acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) {
      float r = alpha * acc;
      if (bias) r += __half2float(bias[row]);
      if (residual) r += __half2float(residual[row]);
      if (beta != 0.f) r += beta * __half2float(y[row]);
      if (gelu) r = 0.5f * r * (1.f + erff(0.7071067811865475f * r));
      y[row] = __float2half(r);
    }
  }

  // Fused fp16 single-vector GEMM with bias, residual and optional GELU
  // epilogue.
  // Called from ops::Gemm before the generic dispatch; returns false when the
  // call is not the per-token projection form (m = 1, ta = false, tb = true,
  // contiguous fp16 operands, bias of length n, residual absent or of
  // length n) so the caller falls back to the generic path. Fusing the
  // epilogue removes the standalone bias-add / residual-add kernel launch
  // that follows every decoder projection.
  static bool gemv_fused_bias(bool transpose_a, bool transpose_b,
                       float alpha, float beta,
                       const StorageView& a, const StorageView& b,
                       StorageView& c, const StorageView& bias,
                       const StorageView* residual, bool gelu) {
    if (a.dtype() != DataType::FLOAT16 || b.dtype() != DataType::FLOAT16
        || bias.dtype() != DataType::FLOAT16 || a.device() != Device::CUDA
        || b.device() != a.device() || bias.device() != a.device() || c.device() != a.device()
        || c.dtype() != a.dtype())
      return false;
    if (residual && (residual->dtype() != DataType::FLOAT16
                     || residual->device() != Device::CUDA
                     || residual->size() != bias.size()))
      return false;
    if (transpose_a || !transpose_b || a.rank() < 2 || b.rank() != 2 || a.dim(-1) <= 0)
      return false;
    const dim_t k = a.dim(-1);
    const dim_t n = b.dim(-2);
    const dim_t m = a.size() / k;
    if (m != 1 || n <= 0 || b.size() != n * k || bias.size() != n)
      return false;
    if ((size_t)n * (size_t)k * sizeof(float16_t) > (size_t)256 << 20)
      return false;
    Shape output_shape(a.shape());
    output_shape[output_shape.size() - 2] = m;
    output_shape[output_shape.size() - 1] = n;
    c.resize(std::move(output_shape));
    const float16_t* w = b.data<float16_t>();
    const float16_t* x = a.data<float16_t>();
    const float16_t* bias_p = bias.data<float16_t>();
    const float16_t* residual_p = residual ? residual->data<float16_t>() : nullptr;
    float16_t* y = c.data<float16_t>();
    const dim_t threads = 256;
    const dim_t blocks = (n + threads / 32 - 1) / (threads / 32);
    const bool vec_ok = (k % 8 == 0)
      && ((reinterpret_cast<uintptr_t>(w)
           | reinterpret_cast<uintptr_t>(x)) & 15) == 0;
    if (vec_ok)
      fp16_gemv_kernel_v8<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
        reinterpret_cast<const __half*>(w),
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<__half*>(y),
        (int)n, (int)k, alpha, beta,
        reinterpret_cast<const __half*>(bias_p),
        reinterpret_cast<const __half*>(residual_p), gelu ? 1 : 0);
    else
      fp16_gemv_kernel<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
        reinterpret_cast<const __half*>(w),
        reinterpret_cast<const __half*>(x),
        reinterpret_cast<__half*>(y),
        (int)n, (int)k, alpha, beta,
        reinterpret_cast<const __half*>(bias_p),
        reinterpret_cast<const __half*>(residual_p), gelu ? 1 : 0);
    const auto launch_status = musaGetLastError();
    if (launch_status != musaSuccess)
      throw std::runtime_error("fp16 GEMV+bias launch failed");
    if (std::getenv("CT2_MUSA_GEMM_TRACE") != nullptr) {
      std::fprintf(stderr,
        "FP16_GEMV_FUSED pid=%d rows=%lld k=%lld alpha=%g beta=%g gelu=%d res=%d vec=%d\n",
        (int)getpid(), (long long)n, (long long)k, alpha, beta,
        (int)gelu, (int)(residual != nullptr), (int)vec_ok);
      std::fflush(stderr);
    }
    return true;
  }


#ifdef CT2_MUSA_WHISPER_MP31
  // Each thread consumes a float4 and preserves the FP16 rounding after
  // GEMM and after adding the bias. The residual may alias the output.
  struct WhisperGelu {
    __device__ __half operator()(const __half& bias, const float& value) const {
      const __half rounded = __float2half_rn(value);
      const __half sum = cuda::plus<__half>()(bias, rounded);
      return cuda::gelu_func<__half>()(sum);
    }
  };

  template<bool Residual>
  __global__ void whisper_projection_epilogue(const float* in, const __half* bias,
                                             const __half* residual, __half* out,
                                             int count, int width) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i >= count)
      return;
    const float4 x = reinterpret_cast<const float4*>(in)[i / 4];
    const float values[4] = {x.x, x.y, x.z, x.w};
    const int col = i % width;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      __half value = bias[col + j] + __float2half(values[j]);
      if (Residual)
        value = value + residual[i + j];
      out[i + j] = value;
    }
  }
#endif

  // FP16 storage, FP32 accumulation. CT2 uses row-major storage; MUBLAS
  // sees swapped operands and dimensions. Only non-overlapping output batches
  // and disjoint-or-broadcast input batches are handled here.
  static bool fp32_output_layout(bool ta, bool tb, dim_t m, dim_t n, dim_t k,
                                 dim_t lda, dim_t ldb, dim_t ldc,
                                 dim_t sa, dim_t sb, dim_t sc, dim_t batch) {
    const auto imax = std::numeric_limits<int>::max();
    if (m <= 0 || n <= 0 || k <= 0 || batch <= 0 || m > imax || n > imax
        || k > imax || batch > imax || lda > imax || ldb > imax || ldc > imax
        || lda < (ta ? m : k) || ldb < (tb ? k : n) || ldc < n
        || sa < 0 || sb < 0 || sc < 0) return false;
    // Padded leading dimensions produced NaNs in a dedicated test.
    if (lda != (ta ? m : k) || ldb != (tb ? k : n) || ldc != n) return false;
    if (m * n > std::numeric_limits<cuda::index_t>::max()) return false;
    const dim_t aspan = ((ta ? k : m) - 1) * lda + (ta ? m : k);
    const dim_t bspan = ((tb ? n : k) - 1) * ldb + (tb ? k : n);
    const dim_t cspan = (m - 1) * ldc + n;
    if (batch > 1 && ((sa != 0 && sa != aspan) || (sb != 0 && sb != bspan) || sc != cspan))
      return false;
    const dim_t max_elements = std::numeric_limits<dim_t>::max() / sizeof(float);
    return cspan <= max_elements && (batch == 1 || sc <= (max_elements - cspan) / (batch - 1));
  }

  static void fp32_output_gemm(bool batched, bool ta, bool tb,
                               dim_t m, dim_t n, dim_t k, float alpha,
                               const float16_t* a, dim_t lda, dim_t sa,
                               const float16_t* b, dim_t ldb, dim_t sb,
                               float beta, float16_t* c, dim_t ldc, dim_t sc, dim_t batch,
                               const float16_t* bias = nullptr, const float16_t* residual = nullptr,
                               bool gelu = false) {
    const dim_t cspan = (m - 1) * ldc + n;
    const dim_t count = (batch - 1) * sc + cspan;
    // Keep one temporary FP32 output buffer per CT2 worker thread. StorageView's
    // CUDA allocator also caches blocks, but retaining the view avoids repeating
    // wrapper construction and allows resize() to reuse the same allocation for
    // the decoder's recurring shapes.
    // Keep the view alive until the worker thread exits. Intentionally leak the
    // view object because its destructor can call the MUSA allocator after the
    // runtime has started shutting down. The allocator-owned block is reclaimed
    // with the process, while normal inference calls reuse it safely.
    static thread_local StorageView* tmp = new StorageView(DataType::FLOAT32, Device::CUDA);
    const dim_t reserved_before = tmp->reserved_memory();
    tmp->resize(Shape{count});
    const dim_t reserved_after = tmp->reserved_memory();
    float* out = tmp->data<float>();
    const bool trace = std::getenv("CT2_MUSA_GEMM_TRACE") != nullptr;
    static std::atomic<unsigned long long> calls{0};
    const auto seq = ++calls;
    if (trace) {
      std::fprintf(stderr,"FP32_C_GEMM seq=%llu pid=%d api=%s m=%lld n=%lld k=%lld ta=%d tb=%d Atype=FP16 Btype=FP16 Ctype=FP32 lda=%lld ldb=%lld ldc=%lld strideA=%lld strideB=%lld strideC=%lld batch=%lld alpha=%g beta=%g temp=%p elements=%lld stream=%p\n",
        seq,(int)getpid(),batched?"mublasGemmStridedBatchedEx":"mublasGemmEx",
        (long long)n,(long long)m,(long long)k,(int)(tb?CUBLAS_OP_T:CUBLAS_OP_N),(int)(ta?CUBLAS_OP_T:CUBLAS_OP_N),
        (long long)ldb,(long long)lda,(long long)ldc,(long long)sb,(long long)sa,(long long)sc,(long long)batch,
        alpha,beta,(void*)out,(long long)count,(void*)cuda::get_cuda_stream());
      std::fprintf(stderr,"FP32_C_BUFFER seq=%llu count=%lld reserved_before=%lld reserved_after=%lld reused=%d\n",
        seq,(long long)count,(long long)reserved_before,(long long)reserved_after,
        reserved_after >= reserved_before && reserved_before >= count * sizeof(float));
      std::fflush(stderr);
    }
    // Never convert padding or read uninitialized C when beta is zero.
    if (beta != 0.f) {
      if (ldc == n && sc == m * n) {
        primitives<Device::CUDA>::convert(c, out, count);
      } else {
        for (dim_t t = 0; t < batch; ++t) {
          if (ldc == n) primitives<Device::CUDA>::convert(c+t*sc, out+t*sc, m*n);
          else for (dim_t row=0; row<m; ++row)
            primitives<Device::CUDA>::convert(c+t*sc+row*ldc, out+t*sc+row*ldc, n);
        }
      }
    }
    const auto handle = cuda::get_cublas_handle();
    mublasPointerMode_t scalar_mode{};
    CUBLAS_CHECK(mublasGetPointerMode(handle, &scalar_mode));
    if (scalar_mode != MUBLAS_POINTER_MODE_HOST)
      throw std::invalid_argument("MUSA FP32-C GEMM requires host scalar pointer mode");
    const auto gemm_status = batched
      ? cublasGemmStridedBatchedEx(handle,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,
          n,m,k,&alpha,b,MUSA_R_16F,ldb,sb,a,MUSA_R_16F,lda,sa,&beta,out,MUSA_R_32F,ldc,sc,batch,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)
      : cublasGemmEx(handle,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,
          n,m,k,&alpha,b,MUSA_R_16F,ldb,a,MUSA_R_16F,lda,&beta,out,MUSA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
    if (trace) { std::fprintf(stderr,"FP32_C_RETURN seq=%llu status=%d\n",seq,(int)gemm_status);std::fflush(stderr); }
    CUBLAS_CHECK(gemm_status);
#ifdef CT2_MUSA_WHISPER_MP31
    if (bias && gelu) {
      cuda::binary_transform(bias, out, c, count, WhisperGelu(),
                             cuda::repeat_vec_block<cuda::index_t>(1, n));
      return;
    }
    if (bias) {
      const int blocks = (count + 1023) / 1024;
      const auto* add = reinterpret_cast<const __half*>(bias);
      auto* dst = reinterpret_cast<__half*>(c);
      const auto stream = cuda::get_cuda_stream();
      if (residual) {
        const auto* skip = reinterpret_cast<const __half*>(residual);
        whisper_projection_epilogue<true><<<blocks, 256, 0, stream>>>(out, add, skip, dst, count, n);
      } else {
        whisper_projection_epilogue<false><<<blocks, 256, 0, stream>>>(out, add, nullptr, dst, count, n);
      }
      CUDA_CHECK(musaGetLastError());
      return;
    }
#endif
    if (ldc == n && sc == m * n) {
      primitives<Device::CUDA>::convert(out, c, count);
    } else {
      for (dim_t t = 0; t < batch; ++t) {
        if (ldc == n) primitives<Device::CUDA>::convert(out+t*sc, c+t*sc, m*n);
        else for (dim_t row=0; row<m; ++row)
          primitives<Device::CUDA>::convert(out+t*sc+row*ldc, c+t*sc+row*ldc, n);
      }
    }
    // StorageView's allocator records stream completion before cross-stream reuse.
  }

  namespace ops {
    template<>
    bool Gemm::try_compute_with_epilogue<Device::CUDA>(const StorageView& a,
                                                        const StorageView& b,
                                                        StorageView& c,
                                                        const StorageView* a_shift_compensation,
                                                        const StorageView* bias,
                                                        const StorageView* residual) const {
      if (a_shift_compensation || _a_is_packed || _b_is_packed || !bias
          || (_activation_type && *_activation_type != ActivationType::GELU))
        return false;
#ifdef CT2_MUSA_WHISPER_MP31
      const auto same_device = [](const StorageView& x, const StorageView& y) {
        return x.device() == y.device() && x.device_index() == y.device_index();
      };
      if ((!_activation_type || !residual) && !_trans_a && _trans_b && _alpha == 1 && _beta == 0
          && musa::whisper_projections_enabled() && !cuda::use_true_fp16_gemm()
          && a.dtype() == DataType::FLOAT16 && b.dtype() == a.dtype()
          && c.dtype() == a.dtype() && bias->dtype() == a.dtype()
          && a.device() == Device::CUDA && same_device(a, b) && same_device(a, c)
          && same_device(a, *bias) && a.rank() >= 2 && b.rank() == 2
          && a.dim(-1) == b.dim(1) && bias->size() == b.dim(0)) {
        const dim_t n = b.dim(0);
        const dim_t k = b.dim(1);
        // Dense FP16 projections in Whisper small. Keep the existing GEMV
        // implementation for a single row and the original GELU operation.
        if ((k == 768 && (n == 768 || n == 2304 || n == 3072))
            || (k == 3072 && n == 768)) {
          const dim_t m = a.size() / k;
          if (m > 1 && m <= 128 * 1500
              && (!residual || (same_device(a, *residual) && residual->dtype() == a.dtype()
                                && residual->size() == m * n))) {
            auto shape = a.shape();
            shape.back() = n;
            c.resize(std::move(shape));
            fp32_output_gemm(false, false, true, m, n, k, 1.f,
                             a.data<float16_t>(), k, 0, b.data<float16_t>(), k, 0,
                             0.f, c.data<float16_t>(), n, 0, 1, bias->data<float16_t>(),
                             residual ? residual->data<float16_t>() : nullptr, _activation_type != nullptr);
            return true;
          }
        }
      }
#endif
      return gemv_fused_bias(_trans_a, _trans_b, _alpha, _beta,
                             a, b, c, *bias, residual, _activation_type != nullptr);
    }
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm(bool, bool,
                                      bool transpose_a, bool transpose_b,
                                      dim_t m, dim_t n, dim_t k,
                                      float alpha,
                                      const float16_t* a, dim_t lda,
                                      const float16_t* b, dim_t ldb,
                                      float beta,
                                      float16_t* c, dim_t ldc,
                                      const float16_t*) {
    const __half alpha_h = alpha;
    const __half beta_h = beta;

    const void* alpha_ptr = &alpha_h;
    const void* beta_ptr = &beta_h;
    cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    const bool diag_true_fp16 = cuda::use_true_fp16_gemm();
    // Single-vector fast path (GEMV). The decoder's per-token projections
    // arrive as m = 1, ta = false, tb = true: A is the [1, k] activation
    // vector and B is the [n, k] row-major weight matrix, which is exactly a
    // warp-per-row dot product over the weight rows. The mirrored n = 1
    // layout (weight in A, vector in B) is routed the same way. The 256 MB
    // gate is only a sanity bound for pathological sizes; the vectorized
    // kernel beats the MUBLAS compatibility path on every measured shape,
    // including lm_head (51872x1280: 119us vs 145us).
    {
      const float16_t* gemv_w = nullptr;
      const float16_t* gemv_x = nullptr;
      dim_t gemv_rows = 0;
      if (!diag_true_fp16 && m == 1 && !transpose_a && transpose_b
          && n > 0 && k > 0 && lda == k && ldb == k && ldc == n) {
        gemv_w = b; gemv_x = a; gemv_rows = n;
      } else if (!diag_true_fp16 && n == 1 && !transpose_a
                 && m > 0 && k > 0 && lda == k && ldc == 1
                 && ldb == (transpose_b ? k : 1)) {
        gemv_w = a; gemv_x = b; gemv_rows = m;
      }
      if (gemv_w
          && (size_t)gemv_rows * (size_t)k * sizeof(float16_t) <= (size_t)256 << 20) {
        const dim_t threads = 256;
        const dim_t blocks = (gemv_rows + threads / 32 - 1) / (threads / 32);
        const bool vec_ok = (k % 8 == 0)
          && ((reinterpret_cast<uintptr_t>(gemv_w)
               | reinterpret_cast<uintptr_t>(gemv_x)) & 15) == 0;
        if (vec_ok)
          fp16_gemv_kernel_v8<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
            reinterpret_cast<const __half*>(gemv_w),
            reinterpret_cast<const __half*>(gemv_x),
            reinterpret_cast<__half*>(c),
            (int)gemv_rows, (int)k, alpha, beta, nullptr, nullptr, 0);
        else
          fp16_gemv_kernel<<<blocks, threads, 0, cuda::get_cuda_stream()>>>(
            reinterpret_cast<const __half*>(gemv_w),
            reinterpret_cast<const __half*>(gemv_x),
            reinterpret_cast<__half*>(c),
            (int)gemv_rows, (int)k, alpha, beta, nullptr, nullptr, 0);
        const auto launch_status = musaGetLastError();
        if (launch_status != musaSuccess)
          throw std::runtime_error("fp16 GEMV launch failed");
        if (std::getenv("CT2_MUSA_GEMM_TRACE") != nullptr) {
          std::fprintf(stderr,
            "FP16_GEMV pid=%d rows=%lld k=%lld alpha=%g beta=%g vec=%d blocks=%lld threads=%lld stream=%p\n",
            (int)getpid(), (long long)gemv_rows, (long long)k, alpha, beta,
            (int)vec_ok, (long long)blocks, (long long)threads,
            (void*)cuda::get_cuda_stream());
          std::fflush(stderr);
        }
        return;
      }
    }
    if (!diag_true_fp16 && fp32_output_layout(transpose_a,transpose_b,m,n,k,lda,ldb,ldc,0,0,0,1)) {
      fp32_output_gemm(false,transpose_a,transpose_b,m,n,k,alpha,a,lda,0,b,ldb,0,beta,c,ldc,0,1);
      return;
    }

    if (!diag_true_fp16) {
      alpha_ptr = &alpha;
      beta_ptr = &beta;
      compute_type = CUBLAS_COMPUTE_32F;
    }

    // Diagnostics only: preserve the original non-strided FP16 API path.
    const auto handle = cuda::get_cublas_handle();
    const auto ta = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
    const auto tb = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
    const bool trace = std::getenv("CT2_MUSA_GEMM_TRACE") != nullptr;
    if (trace) {
      std::fprintf(stderr,
        "PLAIN_GEMM_API pid=%d tid=%ld name=mublasGemmEx m=%lld n=%lld k=%lld transA=%d transB=%d "
        "A=%p Atype=MUSA_R_16F(%d) lda=%lld B=%p Btype=MUSA_R_16F(%d) ldb=%lld C=%p Ctype=MUSA_R_16F(%d) ldc=%lld "
        "compute=%d algo=%d alpha=%g beta=%g scalar_type=%s batch=NA strides=NA stream=%p compatible_path=NONE\n",
        (int)getpid(),(long)syscall(SYS_gettid),(long long)n,(long long)m,(long long)k,(int)ta,(int)tb,
        (const void*)b,(int)MUSA_R_16F,(long long)ldb,(const void*)a,(int)MUSA_R_16F,(long long)lda,
        (void*)c,(int)MUSA_R_16F,(long long)ldc,(int)compute_type,(int)CUBLAS_GEMM_DEFAULT,
        diag_true_fp16?(double)alpha_h:(double)alpha,diag_true_fp16?(double)beta_h:(double)beta,
        diag_true_fp16?"host_half":"host_float",(void*)cuda::get_cuda_stream());
      std::fflush(stderr);
    }
    const auto api_result = cublasGemmEx(handle, ta, tb, n, m, k, alpha_ptr,
                              b, MUSA_R_16F, ldb, a, MUSA_R_16F, lda,
                              beta_ptr, c, MUSA_R_16F, ldc, compute_type, CUBLAS_GEMM_DEFAULT);
    if (trace) { std::fprintf(stderr,"PLAIN_GEMM_RETURN status=%d name=%s\n",(int)api_result,cuda::cublasGetStatusName(api_result));std::fflush(stderr); }
    CUBLAS_CHECK(api_result);
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm(bool, bool,
                                      bool transpose_a, bool transpose_b,
                                      dim_t m, dim_t n, dim_t k,
                                      float alpha,
                                      const bfloat16_t* a, dim_t lda,
                                      const bfloat16_t* b, dim_t ldb,
                                      float beta,
                                      bfloat16_t* c, dim_t ldc,
                                      const bfloat16_t*) {
    // cuBLAS assumes column-major storage, so swap a and b accordingly.
    CUBLAS_CHECK(cublasGemmEx(cuda::get_cublas_handle(),
                              transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                              transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                              n, m, k,
                              &alpha,
                              b, MUSA_R_16BF, ldb,
                              a, MUSA_R_16BF, lda,
                              &beta,
                              c, MUSA_R_16BF, ldc,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT));
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm(bool, bool,
                                      bool transpose_a, bool transpose_b,
                                      dim_t m, dim_t n, dim_t k,
                                      float alpha,
                                      const int8_t* a, dim_t lda,
                                      const int8_t* b, dim_t ldb,
                                      float beta,
                                      int32_t* c, dim_t ldc,
                                      const int32_t*) {
    int32_t alpha_i = alpha;
    int32_t beta_i = beta;

    // cuBLAS assumes column-major storage, so swap a and b accordingly.
    CUBLAS_CHECK(cublasGemmEx(cuda::get_cublas_handle(),
                              transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                              transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                              n, m, k,
                              &alpha_i,
                              b, MUSA_R_8I, ldb,
                              a, MUSA_R_8I, lda,
                              &beta_i,
                              c, MUSA_R_32I, ldc,
                              CUBLAS_COMPUTE_32I,
                              CUBLAS_GEMM_DEFAULT));
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm_batch_strided(bool transpose_a, bool transpose_b,
                                                    dim_t m, dim_t n, dim_t k,
                                                    float alpha,
                                                    const float* a, dim_t lda, dim_t stridea,
                                                    const float* b, dim_t ldb, dim_t strideb,
                                                    float beta,
                                                    float* c, dim_t ldc, dim_t stridec,
                                                    dim_t batch_size) {
    // cuBLAS assumes column-major storage, so swap a and b accordingly.
    CUBLAS_CHECK(cublasSgemmStridedBatched(cuda::get_cublas_handle(),
                                           transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                                           transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                           n, m, k,
                                           &alpha,
                                           b, ldb, strideb,
                                           a, lda, stridea,
                                           &beta,
                                           c, ldc, stridec,
                                           batch_size));
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm_batch_strided(bool transpose_a, bool transpose_b,
                                                    dim_t m, dim_t n, dim_t k,
                                                    float alpha,
                                                    const float16_t* a, dim_t lda, dim_t stridea,
                                                    const float16_t* b, dim_t ldb, dim_t strideb,
                                                    float beta,
                                                    float16_t* c, dim_t ldc, dim_t stridec,
                                                    dim_t batch_size) {
    static std::atomic<unsigned long long> calls{0};
    const auto call_id = ++calls;
    const bool true_fp16 = cuda::use_true_fp16_gemm();
    const bool compatible = !true_fp16 && fp32_output_layout(transpose_a,transpose_b,m,n,k,
                                                            lda,ldb,ldc,stridea,strideb,stridec,batch_size);
#ifdef CT2_MUSA_WHISPER_MP31
    // Only single-query, contiguous FP16 attention in the scoped Whisper
    // small batch path. Leave prefill, broadcast and other models on muBLAS.
    if (compatible && !transpose_a && m == 1 && beta == 0.f
        && batch_size >= 12 && batch_size <= 1536 && batch_size % 12 == 0
        && stridea == k && strideb == n * k && stridec == n
        && ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 7) == 0
        && musa::whisper_projections_enabled()) {
      if (transpose_b && k == 64 && (n == 1500 || n <= 224) && alpha == 0.125f) {
        musa::launch_whisper_attention<true>(a, b, c, batch_size, n);
        return;
      }
      if (!transpose_b && n == 64 && (k == 1500 || k <= 224) && alpha == 1.f) {
        musa::launch_whisper_attention<false>(a, b, c, batch_size, k);
        return;
      }
    }
#endif
    if (compatible) {
      fp32_output_gemm(true,transpose_a,transpose_b,m,n,k,alpha,a,lda,stridea,b,ldb,strideb,beta,c,ldc,stridec,batch_size);
    } else {
      const __half ah = alpha, bh = beta;
      const void* ap = true_fp16 ? static_cast<const void*>(&ah) : static_cast<const void*>(&alpha);
      const void* bp = true_fp16 ? static_cast<const void*>(&bh) : static_cast<const void*>(&beta);
      const auto handle = cuda::get_cublas_handle();
      const auto ta = transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
      const auto tb = transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
      const auto compute = true_fp16 ? CUBLAS_COMPUTE_16F : CUBLAS_COMPUTE_32F;
      const auto algo = CUBLAS_GEMM_DEFAULT;
      const bool trace = std::getenv("CT2_MUSA_GEMM_TRACE") != nullptr;
      if (trace) {
        int device = -1;
        const auto device_status = musaGetDevice(&device);
        mublasPointerMode_t pointer_mode{};
        const auto pointer_status = mublasGetPointerMode(handle, &pointer_mode);
        musaStream_t stream{};
        const auto stream_status = mublasGetStream(handle, &stream);
        std::fprintf(stderr,
          "CT2_ELSE_BEGIN seq=%llu pid=%d tid=%ld compatible=%d "
          "conditions fp32_accum=%d trans_a_N=%d trans_b_T=%d m384=%d n3000=%d k240=%d "
          "lda240=%d ldb240=%d ldc3000=%d batch1=%d stridea_valid=%d strideb720000=%d stridec1152000=%d\n",
          call_id, (int)getpid(), (long)syscall(SYS_gettid), (int)compatible,
          !true_fp16, !transpose_a, transpose_b, m==384, n==3000, k==240,
          lda==240, ldb==240, ldc==3000, batch_size==1, stridea==0||stridea==92160,
          strideb==720000, stridec==1152000);
        std::fprintf(stderr,
          "CT2_INTERNAL seq=%llu m=%lld n=%lld k=%lld transpose_a=%d transpose_b=%d lda=%lld ldb=%lld ldc=%lld stridea=%lld strideb=%lld stridec=%lld batch=%lld\n",
          call_id,(long long)m,(long long)n,(long long)k,transpose_a,transpose_b,
          (long long)lda,(long long)ldb,(long long)ldc,(long long)stridea,(long long)strideb,(long long)stridec,(long long)batch_size);
        std::fprintf(stderr,
          "MUBLAS_API seq=%llu name=mublasGemmStridedBatchedEx m=%lld n=%lld k=%lld "
          "transA=%s(%d) transB=%s(%d) A=%p Atype=MUSA_R_16F(%d) lda=%lld strideA=%lld "
          "B=%p Btype=MUSA_R_16F(%d) ldb=%lld strideB=%lld C=%p Ctype=MUSA_R_16F(%d) ldc=%lld strideC=%lld batch=%lld "
          "compute=%s(%d) algo=MUBLAS_GEMM_DEFAULT(%d) alpha_host=%g beta_host=%g scalar_type=%s "
          "pointer_mode=%s(%d) pointer_query_status=%d device=%d device_query_status=%d stream=%p stream_query_status=%d stride_unit=elements\n",
          call_id,(long long)n,(long long)m,(long long)k,
          transpose_b?"MUBLAS_OP_T":"MUBLAS_OP_N",(int)ta,transpose_a?"MUBLAS_OP_T":"MUBLAS_OP_N",(int)tb,
          (const void*)b,(int)MUSA_R_16F,(long long)ldb,(long long)strideb,
          (const void*)a,(int)MUSA_R_16F,(long long)lda,(long long)stridea,
          (void*)c,(int)MUSA_R_16F,(long long)ldc,(long long)stridec,(long long)batch_size,
          true_fp16?"MUBLAS_COMPUTE_16F":"MUBLAS_COMPUTE_32F",(int)compute,(int)algo,
          true_fp16?(double)ah:(double)alpha,true_fp16?(double)bh:(double)beta,true_fp16?"host_half":"host_float",
          pointer_mode==MUBLAS_POINTER_MODE_HOST?"HOST":"DEVICE",(int)pointer_mode,(int)pointer_status,
          device,(int)device_status,(void*)stream,(int)stream_status);
        std::fflush(stderr);
      }
      const auto api_status = cublasGemmStridedBatchedEx(handle, ta, tb, n, m, k, ap,
                                              b, MUSA_R_16F, ldb, strideb,
                                              a, MUSA_R_16F, lda, stridea, bp,
                                              c, MUSA_R_16F, ldc, stridec, batch_size,
                                              compute, algo);
      if (trace) {
        std::fprintf(stderr,"MUBLAS_RETURN seq=%llu status=%d name=%s\n",call_id,(int)api_status,cuda::cublasGetStatusName(api_status));
        std::fflush(stderr);
      }
      CUBLAS_CHECK(api_status);
    }
  }

  template<>
  template<>
  void primitives<Device::CUDA>::gemm_batch_strided(bool transpose_a, bool transpose_b,
                                                    dim_t m, dim_t n, dim_t k,
                                                    float alpha,
                                                    const bfloat16_t* a, dim_t lda, dim_t stridea,
                                                    const bfloat16_t* b, dim_t ldb, dim_t strideb,
                                                    float beta,
                                                    bfloat16_t* c, dim_t ldc, dim_t stridec,
                                                    dim_t batch_size) {
    // cuBLAS assumes column-major storage, so swap a and b accordingly.
    CUBLAS_CHECK(cublasGemmStridedBatchedEx(cuda::get_cublas_handle(),
                                            transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N,
                                            transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                                            n, m, k,
                                            &alpha,
                                            b, MUSA_R_16BF, ldb, strideb,
                                            a, MUSA_R_16BF, lda, stridea,
                                            &beta,
                                            c, MUSA_R_16BF, ldc, stridec,
                                            batch_size,
                                            CUBLAS_COMPUTE_32F,
                                            CUBLAS_GEMM_DEFAULT));
  }

  template <typename T>
  class exp_minus_max_func {
  private:
    const float _max_value;

  public:
    exp_minus_max_func(const float max_value)
      : _max_value(max_value)
    {
    }

    __host__ __device__ float operator()(T x) {
      return expf(float(x) - _max_value);
    }
  };

  template<>
  template <typename T>
  float primitives<Device::CUDA>::logsumexp(const T* x, dim_t size) {
    const float max_value = max(x, size);

    auto exp_it = thrust::make_transform_iterator(
      thrust::device_pointer_cast(cuda::device_cast(x)),
      exp_minus_max_func<cuda::device_type<T>>(max_value));

    const float exp_sum = THRUST_CALL(thrust::reduce, exp_it, exp_it + size);
    return std::log(exp_sum) + max_value;
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::sin(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::sin_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::cos(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::cos_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::tanh(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::tanh_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::exp(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::exp_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void primitives<Device::CUDA>::log(const T* x, T* y, dim_t size) {
    cuda::unary_transform(x, y, size, cuda::log_func<cuda::device_type<T>>());
  }

  template<>
  template <typename T>
  void cross_device_primitives<Device::CPU, Device::CUDA>::copy(const T* x, T* y, dim_t size) {
    CUDA_CHECK(musaMemcpyAsync(y, x, size * sizeof (T), musaMemcpyHostToDevice, cuda::get_cuda_stream()));
  }

  template<>
  template <typename T>
  void cross_device_primitives<Device::CUDA, Device::CPU>::copy(const T* x, T* y, dim_t size) {
    CUDA_CHECK(musaMemcpyAsync(y, x, size * sizeof (T), musaMemcpyDeviceToHost, cuda::get_cuda_stream()));
  }

#define DECLARE_IMPL(T)                                                 \
  template T                                                            \
  primitives<Device::CUDA>::at(const T* x, dim_t index);                \
  template void                                                         \
  primitives<Device::CUDA>::fill(T* x, T a, dim_t size);                \
  template void                                                         \
  primitives<Device::CUDA>::strided_fill(T* x, T a, dim_t inc_x, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::indexed_fill(T*, T, const int32_t*, dim_t); \
  template void                                                         \
  primitives<Device::CUDA>::copy<T>(const T* x, T* y, dim_t size);      \
  template T                                                            \
  primitives<Device::CUDA>::sum(const T* array, dim_t size);            \
  template dim_t                                                        \
  primitives<Device::CUDA>::max_element(const T* array, dim_t size);    \
  template T                                                            \
  primitives<Device::CUDA>::max(const T* array, dim_t size);            \
  template void                                                         \
  primitives<Device::CUDA>::add(T a, const T* x, T* y, dim_t size);     \
  template void                                                         \
  primitives<Device::CUDA>::add(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::add_batch_broadcast(const T* a, const T* b, \
                                                T* c, dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::CUDA>::add_depth_broadcast(const T* a, const T* b, \
                                                T* c, dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::CUDA>::add_block_broadcast(const T* a, const T* b, \
                                                T* c, dim_t block, dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::CUDA>::sub(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::min(T a, const T* x, T* y, dim_t size);      \
  template void                                                         \
  primitives<Device::CUDA>::min(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::max(T a, const T* x, T* y, dim_t size);     \
  template void                                                         \
  primitives<Device::CUDA>::max(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::mul(T a, const T* x, T* y, dim_t size);     \
  template void                                                         \
  primitives<Device::CUDA>::mul(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::CUDA>::mul_batch_broadcast(const T* a, const T* b, \
                                                T* c, dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::CUDA>::penalize_previous_tokens(T*,                \
                                                     const T*,          \
                                                     const int32_t*,    \
                                                     T,                 \
                                                     dim_t,             \
                                                     dim_t,             \
                                                     dim_t);            \
  template void                                                         \
  primitives<Device::CUDA>::transpose_2d(const T* a,                    \
                                         const dim_t* dims,             \
                                         T* b);                         \
  template void                                                         \
  primitives<Device::CUDA>::transpose_3d(const T* a,                    \
                                         const dim_t* dims,             \
                                         const dim_t* perm,             \
                                         T* b);                         \
  template void                                                         \
  primitives<Device::CUDA>::transpose_4d(const T* a,                    \
                                         const dim_t* dims,             \
                                         const dim_t* perm,             \
                                         T* b);                         \
  template void                                                         \
  cross_device_primitives<Device::CPU, Device::CUDA>::copy<T>(const T*, T*, dim_t); \
  template void                                                         \
  cross_device_primitives<Device::CUDA, Device::CPU>::copy<T>(const T*, T*, dim_t);

  DECLARE_ALL_TYPES(DECLARE_IMPL)


#define DECLARE_FLOAT_IMPL(T)                                           \
  template void primitives<Device::CUDA>::relu(const T*, T*, dim_t);    \
  template void primitives<Device::CUDA>::gelu(const T*, T*, dim_t);    \
  template void primitives<Device::CUDA>::gelu_tanh(const T*, T*, dim_t); \
  template void primitives<Device::CUDA>::gelu_sigmoid(const T*, T*, dim_t); \
  template void primitives<Device::CUDA>::sigmoid(const T*, T*, dim_t);   \
  template void primitives<Device::CUDA>::swish(const T*, T*, dim_t);   \
  template float primitives<Device::CUDA>::logsumexp(const T*, dim_t);  \
  template void primitives<Device::CUDA>::sin(const T*, T*, dim_t);     \
  template void primitives<Device::CUDA>::cos(const T*, T*, dim_t);     \
  template void primitives<Device::CUDA>::tanh(const T*, T*, dim_t);    \
  template void primitives<Device::CUDA>::exp(const T*, T*, dim_t);     \
  template void primitives<Device::CUDA>::log(const T*, T*, dim_t);

  DECLARE_FLOAT_IMPL(float)
  DECLARE_FLOAT_IMPL(float16_t)
  DECLARE_FLOAT_IMPL(bfloat16_t)

}

#ifdef CT2_WITH_MUSA
#  include "whisper_timestamp.cuh"
#endif
