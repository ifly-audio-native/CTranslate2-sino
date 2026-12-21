#pragma once

#include <string>

#ifdef CT2_USE_HIP
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <thrust/execution_policy.h>
#include <hipcub/hipcub.hpp>
#ifdef CT2_WITH_TENSOR_PARALLEL
  #include <cuda/mpi_stub.h>
  #include <rccl/rccl.h>
#endif

#define cub hipcub
#define musaError_t hipError_t
#define musaSuccess hipSuccess
#define musaGetErrorString hipGetErrorString
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define musaStream_t  hipStream_t
#define cublasHandle_t hipblasHandle_t
#define musaDeviceProp hipDeviceProp_t

#define musaGetDevice hipGetDevice
#define musaSetDevice hipSetDevice
#define musaDeviceSynchronize hipDeviceSynchronize
#define musaStreamSynchronize hipStreamSynchronize

#else
#include <musa_runtime.h>
#include <mublas.h>

#define cudaGetDevice musaGetDevice
#define cudaSetDevice musaSetDevice
#define cudaGetLastError musaGetLastError
#define cudaDeviceSynchronize musaDeviceSynchronize
#define cudaStreamSynchronize musaStreamSynchronize
#ifdef __MUSACC__
#  include <thrust/execution_policy.h>
#endif

#ifdef CT2_WITH_TENSOR_PARALLEL
#  include <cuda/mpi_stub.h>
#  include <mccl.h>
#endif
#ifdef CT2_WITH_CUDNN
#  include <mudnn.h>
#endif

// Map cuBLAS naming to muBLAS naming for MUSA
#define cublasStatus_t mublasStatus
#define CUBLAS_STATUS_SUCCESS MUBLAS_STATUS_SUCCESS
#define cublasHandle_t mublasHandle_t
#define cublasOperation_t mublasOperation_t
#define CUBLAS_OP_N MUBLAS_OP_N
#define CUBLAS_OP_T MUBLAS_OP_T
#define cublasMath_t mublasMath_t
#define CUBLAS_DEFAULT_MATH MUBLAS_DEFAULT_MATH
#define CUBLAS_TENSOR_OP_MATH MUBLAS_TENSOR_OP_MATH
#define cublasSgemm_v2 mublasSgemm
#define cublasSgemm mublasSgemm
#define cublasSgemmStridedBatched mublasSgemmStridedBatched
#define cublasGemmStridedBatchedEx mublasGemmStridedBatchedEx
#define cublasGemmEx mublasGemmEx
#define cublasGetMathMode mublasGetMathMode
#define cublasComputeType_t mublasComputeType_t
#define CUBLAS_COMPUTE_16F MUBLAS_COMPUTE_16F
#define CUBLAS_COMPUTE_32F MUBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32I MUBLAS_COMPUTE_32I
#define CUBLAS_GEMM_DEFAULT MUBLAS_GEMM_DEFAULT

#endif

#include "ctranslate2/types.h"
#include "ctranslate2/utils.h"

namespace ctranslate2 {
  namespace cuda {

#ifdef CT2_WITH_TENSOR_PARALLEL
#define MPI_CHECK(ans)                                                  \
  {                                                                     \
    int e = ans;                                                        \
    if( e != MPI_SUCCESS )                                              \
      THROW_RUNTIME_ERROR("MPI failed with error "                      \
                          + std::to_string(e));                         \
  }

#define NCCL_CHECK(ans)                                                 \
  {                                                                     \
    mcclResult_t r = ans;                                               \
    if( r != mcclSuccess )                                              \
      THROW_RUNTIME_ERROR("MCCL failed with error "                     \
                          + std::to_string(r));                         \
  }
#endif

#define CUDA_CHECK(ans)                                                 \
    {                                                                   \
      musaError_t code = (ans);                                         \
      if (code != musaSuccess)                                          \
        THROW_RUNTIME_ERROR("CUDA failed with error "                   \
                            + std::string(musaGetErrorString(code)));   \
    }

#define CUBLAS_CHECK(ans)                                               \
    {                                                                   \
      cublasStatus_t status = (ans);                                    \
      if (status != CUBLAS_STATUS_SUCCESS)                              \
        THROW_RUNTIME_ERROR("cuBLAS failed with status "                \
                            + std::string(ctranslate2::cuda::cublasGetStatusName(status))); \
    }

#define CUDNN_CHECK(ans)                                                \
    {                                                                   \
      mudnnStatus_t status = (ans);                                     \
      if (status != MUDNN_STATUS_SUCCESS)                               \
        THROW_RUNTIME_ERROR("cuDNN failed with status "                 \
                            + std::string(mudnnGetErrorString(status))); \
    }

#define TENSOR_CHECK(ans, message)                                      \
    {                                                                   \
      if (!ans)                                                 \
        THROW_RUNTIME_ERROR(message);                                   \
    }

    const char* cublasGetStatusName(cublasStatus_t status);

    musaStream_t get_cuda_stream();
    cublasHandle_t get_cublas_handle();
#ifdef CT2_WITH_CUDNN
    mudnnHandle_t get_cudnn_handle();
    mudnnDataType_t get_cudnn_data_type(DataType dtype);
#endif

    int get_gpu_count();
    bool has_gpu();
    const musaDeviceProp& get_device_properties(int device = -1);
    bool gpu_supports_int8(int device = -1);
    bool gpu_has_int8_tensor_cores(int device = -1);
    bool gpu_has_fp16_tensor_cores(int device = -1);
    bool have_same_compute_capability(const std::vector<int>& devices);

    bool use_true_fp16_gemm();
    void use_true_fp16_gemm(bool use);

    class UseTrueFp16GemmInScope {
    public:
      UseTrueFp16GemmInScope(const bool use)
        : _previous_value(use_true_fp16_gemm())
        , _scope_value(use)
      {
        use_true_fp16_gemm(_scope_value);
      }

      ~UseTrueFp16GemmInScope() {
        use_true_fp16_gemm(_previous_value);
      }

    private:
      const bool _previous_value;
      const bool _scope_value;
    };

// Convenience macro to call Thrust functions with a default execution policy.
#ifdef CT2_USE_HIP
#define THRUST_CALL(FUN, ...) FUN(thrust::hip::par_nosync.on(ctranslate2::cuda::get_cuda_stream()), __VA_ARGS__)
#else
#define THRUST_CALL(FUN, ...) FUN(thrust::musa::par_nosync.on(ctranslate2::cuda::get_cuda_stream()), __VA_ARGS__)
#endif

  }
}
