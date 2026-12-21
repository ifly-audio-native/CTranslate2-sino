#pragma once

#include <cnnl.h>
#include <cnrt.h>
#include <limits>
#include <stdexcept>

#include "ctranslate2/allocator.h"
#include "ctranslate2/storage_view.h"
#include "type_dispatch.h"

#define MLU_CHECK(expr)                                                                            \
  do {                                                                                             \
    auto status = (expr);                                                                          \
    if (status != cnrtSuccess)                                                                     \
      throw std::runtime_error(std::string(#expr) + ": " + cnrtGetErrorStr(status));               \
  } while (0)
#define CNNL_CHECK(expr)                                                                           \
  do {                                                                                             \
    auto status = (expr);                                                                          \
    if (status != CNNL_STATUS_SUCCESS)                                                             \
      throw std::runtime_error(std::string(#expr) + ": " + cnnlGetErrorString(status));            \
  } while (0)

namespace ctranslate2 {
  template <> Allocator &get_allocator<Device::MLU>();
  namespace mlu {
    cnrtQueue_t queue();
    cnnlHandle_t handle();
    cnnlDataType_t dtype(DataType type);
    template <typename T> cnnlDataType_t dtype() { return dtype(DataTypeToEnum<T>::value); }
    int checked_dim(dim_t value);

    class Tensor {
    public:
      Tensor(cnnlDataType_t dtype, const Shape &shape, const Shape &strides = {});
      explicit Tensor(const StorageView &x) : Tensor(mlu::dtype(x.dtype()), x.shape()) {}
      ~Tensor() { cnnlDestroyTensorDescriptor(_desc); }
      operator cnnlTensorDescriptor_t() const { return _desc; }
      Tensor(const Tensor &) = delete;
      Tensor &operator=(const Tensor &) = delete;

    private:
      cnnlTensorDescriptor_t _desc = nullptr;
    };

    class Buffer {
    public:
      explicit Buffer(size_t size)
          : _allocator(get_allocator<Device::MLU>()),
            _data(size ? _allocator.allocate(size) : nullptr) {}
      ~Buffer() {
        if (_data)
          _allocator.free(_data);
      }
      void *data() const { return _data; }
      Buffer(const Buffer &) = delete;
      Buffer &operator=(const Buffer &) = delete;

    private:
      Allocator &_allocator;
      void *_data;
    };

    void fill(cnnlDataType_t type, void *dst, const void *value, dim_t size, dim_t stride = 1);
    void copy_tensor(const Tensor &src_desc, const void *src, const Tensor &dst_desc, void *dst);
    // A zero row stride selects CNNL's default contiguous descriptor.
    void copy_rows(cnnlDataType_t type, dim_t rows, dim_t width, dim_t src_stride,
                   dim_t dst_stride, const void* src, void* dst);
    void transpose(cnnlDataType_t type, const void *src, void *dst, const Shape &shape,
                   const Shape &perm);
    void binary(cnnlDataType_t type, cnnlOpTensorDesc_t op, const void *a, const Shape &a_shape,
                const void *b, const Shape &b_shape, void *output, const Shape &output_shape,
                float a_scale = 1, float b_scale = 1);
    void activation(cnnlDataType_t type, cnnlActivationMode_t mode, const void *src, void *dst,
                    dim_t size, bool approximate = false);
    void matmul(cnnlDataType_t type, bool trans_a, bool trans_b, dim_t m, dim_t n, dim_t k,
                float alpha, const void *a, dim_t lda, const void *b, dim_t ldb, float beta,
                void *c, dim_t ldc, dim_t batches = 1, dim_t stride_a = 0, dim_t stride_b = 0,
                dim_t stride_c = 0);
    std::pair<uint64_t, uint64_t> next_random_sequence(size_t count);
    void reduce(cnnlDataType_t type, const void *src, const Shape &shape, void *dst,
                const Shape &output_shape, std::vector<int> axes, cnnlReduceOp_t op,
                void *index = nullptr);
  } // namespace mlu
} // namespace ctranslate2
