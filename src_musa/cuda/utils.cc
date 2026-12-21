#include "./utils.h"

#include <atomic>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

#include "ctranslate2/utils.h"

#include "env.h"

#ifdef CT2_USE_HIP
#define CUBLAS_STATUS_SUCCESS          HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_INITIALIZED  HIPBLAS_STATUS_NOT_INITIALIZED
#define CUBLAS_STATUS_ALLOC_FAILED     HIPBLAS_STATUS_ALLOC_FAILED
#define CUBLAS_STATUS_INVALID_VALUE    HIPBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH    HIPBLAS_STATUS_ARCH_MISMATCH
#define CUBLAS_STATUS_MAPPING_ERROR    HIPBLAS_STATUS_MAPPING_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED HIPBLAS_STATUS_EXECUTION_FAILED
#define CUBLAS_STATUS_INTERNAL_ERROR   HIPBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_NOT_SUPPORTED    HIPBLAS_STATUS_NOT_SUPPORTED
#define CUBLAS_STATUS_LICENSE_ERROR    HIPBLAS_STATUS_UNKNOWN
#define musaStreamDefault hipStreamDefault
#define musaGetDevice hipGetDevice
#define musaStreamCreate hipStreamCreate
#define musaStreamDestroy hipStreamDestroy
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define musaMalloc hipMalloc
#define musaFree hipFree
#define musaGetDeviceCount hipGetDeviceCount
#define musaSuccess hipSuccess
#define musaGetDeviceProperties hipGetDeviceProperties
#else
// Map remaining cuBLAS status names to muBLAS for MUSA
#define CUBLAS_STATUS_NOT_INITIALIZED  MUBLAS_STATUS_INVALID_HANDLE
#define CUBLAS_STATUS_ALLOC_FAILED     MUBLAS_STATUS_MEMORY_ERROR
#define CUBLAS_STATUS_INVALID_VALUE    MUBLAS_STATUS_INVALID_VALUE
#define CUBLAS_STATUS_ARCH_MISMATCH    MUBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_MAPPING_ERROR    MUBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_EXECUTION_FAILED MUBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_INTERNAL_ERROR   MUBLAS_STATUS_INTERNAL_ERROR
#define CUBLAS_STATUS_NOT_SUPPORTED    MUBLAS_STATUS_NOT_IMPLEMENTED
#define CUBLAS_STATUS_LICENSE_ERROR    MUBLAS_STATUS_INTERNAL_ERROR
#define cublasCreate mublasCreate
#define cublasDestroy mublasDestroy
#define cublasSetStream mublasSetStream
#endif

namespace ctranslate2 {
  namespace cuda {

    const char* cublasGetStatusName(cublasStatus_t status)
    {
      switch (status)
      {
      case MUBLAS_STATUS_SUCCESS:
        return "MUBLAS_STATUS_SUCCESS";
      case MUBLAS_STATUS_INVALID_HANDLE:
        return "MUBLAS_STATUS_INVALID_HANDLE";
      case MUBLAS_STATUS_NOT_IMPLEMENTED:
        return "MUBLAS_STATUS_NOT_IMPLEMENTED";
      case MUBLAS_STATUS_INVALID_VALUE:
        return "MUBLAS_STATUS_INVALID_VALUE";
      case MUBLAS_STATUS_MEMORY_ERROR:
        return "MUBLAS_STATUS_MEMORY_ERROR";
      case MUBLAS_STATUS_INTERNAL_ERROR:
        return "MUBLAS_STATUS_INTERNAL_ERROR";
      default:
        return "UNKNOWN";
      }
    }

    // We assign the default CUDA stream to the main thread since it can interact with
    // multiple devices (e.g. load replicas on each GPU). The main thread is created
    // before the others, so it will be the first to see the flag below set to true.
    static std::atomic<bool> is_main_thread(true);

    class CudaStream {
    public:
      CudaStream() {
        if (is_main_thread) {
          is_main_thread = false;
          _stream = musaStreamDefault;
        } else {
          CUDA_CHECK(musaGetDevice(&_device));
          CUDA_CHECK(musaStreamCreate(&_stream));
        }
      }
      ~CudaStream() {
        if (_stream != musaStreamDefault) {
          ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
          musaStreamDestroy(_stream);
        }
      }
      musaStream_t get() const {
        return _stream;
      }
    private:
      int _device;
      musaStream_t _stream;
    };

    class CublasHandle {
    public:
      CublasHandle() {
        CUDA_CHECK(musaGetDevice(&_device));
        CUBLAS_CHECK(cublasCreate(&_handle));
        CUBLAS_CHECK(cublasSetStream(_handle, get_cuda_stream()));
      }
      ~CublasHandle() {
        ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
        cublasDestroy(_handle);
      }
      cublasHandle_t get() const {
        return _handle;
      }
    private:
      int _device;
      cublasHandle_t _handle;
    };

    // We create one cuBLAS/cuDNN handle per host thread. The handle is destroyed
    // when the thread exits.

    musaStream_t get_cuda_stream() {
      static thread_local CudaStream cuda_stream;
      return cuda_stream.get();
    }

    cublasHandle_t get_cublas_handle() {
      static thread_local CublasHandle cublas_handle;
      return cublas_handle.get();
    }

#ifdef CT2_WITH_CUDNN
    class CudnnHandle {
    public:
      CudnnHandle() {
        CUDA_CHECK(musaGetDevice(&_device));
        CUDNN_CHECK(mudnnCreate(&_handle));
        CUDNN_CHECK(mudnnSetStream(_handle, get_cuda_stream()));
      }
      ~CudnnHandle() {
        ScopedDeviceSetter scoped_device_setter(Device::CUDA, _device);
        mudnnDestroy(_handle);
      }
      mudnnHandle_t get() const {
        return _handle;
      }
    private:
      int _device;
      mudnnHandle_t _handle;
    };

    mudnnHandle_t get_cudnn_handle() {
      static thread_local CudnnHandle cudnn_handle;
      return cudnn_handle.get();
    }

    mudnnDataType_t get_cudnn_data_type(DataType dtype) {
      switch (dtype) {
      case DataType::FLOAT32:
        return MUDNN_DATA_FLOAT;
      case DataType::FLOAT16:
        return MUDNN_DATA_HALF;
      case DataType::BFLOAT16:
        return CUDNN_DATA_BFLOAT16;
      case DataType::INT32:
        return MUDNN_DATA_INT32;
      case DataType::INT8:
        return MUDNN_DATA_INT8;
      default:
        throw std::invalid_argument("No cuDNN data type for type " + dtype_name(dtype));
      }
    }
#endif

    int get_gpu_count() {
      int gpu_count = 0;
      musaError_t status = musaGetDeviceCount(&gpu_count);
      if (status != musaSuccess)
        return 0;
      return gpu_count;
    }

    bool has_gpu() {
      return get_gpu_count() > 0;
    }

    const musaDeviceProp& get_device_properties(int device) {
      static thread_local std::vector<std::unique_ptr<musaDeviceProp>> cache;

      if (device < 0) {
        CUDA_CHECK(musaGetDevice(&device));
      }
      if (device >= static_cast<int>(cache.size())) {
        cache.resize(device + 1);
      }

      auto& device_prop = cache[device];
      if (!device_prop) {
        device_prop = std::make_unique<musaDeviceProp>();
        CUDA_CHECK(musaGetDeviceProperties(device_prop.get(), device));
      }
      return *device_prop;
    }

#ifdef CT2_USE_HIP
    // https://rocm.docs.amd.com/en/latest/reference/precision-support.html
    // All archs supported by ROCm 7 support the following precisions

    bool gpu_supports_int8(int device) {
      return true;
    }

    bool gpu_has_int8_tensor_cores(int device) {
      return true;
    }

    bool gpu_has_fp16_tensor_cores(int device) {
      return true;
    }
#else
    // MUSA / Moore Threads S5000 supports int8 and fp16 operations
    bool gpu_supports_int8(int device) {
      (void)device;
      return true;
    }

    bool gpu_has_int8_tensor_cores(int device) {
      (void)device;
      return true;
    }

    bool gpu_has_fp16_tensor_cores(int device) {
      (void)device;
      return true;
    }
#endif

    bool have_same_compute_capability(const std::vector<int>& devices) {
      if (devices.size() > 1) {
        int ref_major = -1;
        int ref_minor = -1;
        for (const int device : devices) {
          const musaDeviceProp& device_prop = get_device_properties(device);
          const int major = device_prop.major;
          const int minor = device_prop.minor;
          if (ref_major < 0) {
            ref_major = major;
            ref_minor = minor;
          } else if (major != ref_major || minor != ref_minor)
            return false;
        }
      }

      return true;
    }

    static thread_local bool true_fp16_gemm = read_bool_from_env("CT2_CUDA_TRUE_FP16_GEMM", true);

    bool use_true_fp16_gemm() {
      return true_fp16_gemm;
    }

    void use_true_fp16_gemm(bool use) {
      true_fp16_gemm = use;
    }

  }
}
