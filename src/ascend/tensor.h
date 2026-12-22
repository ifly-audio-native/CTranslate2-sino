#pragma once

#include "runtime.h"
#include "ctranslate2/storage_view.h"
#include "type_dispatch.h"
#include <aclnn/acl_meta.h>
#include <numeric>

namespace ctranslate2 { namespace ascend {
  inline aclDataType acl_type(DataType type) {
    switch (type) {
    case DataType::FLOAT32: return ACL_FLOAT;
    case DataType::FLOAT16: return ACL_FLOAT16;
    case DataType::BFLOAT16: return ACL_BF16;
    case DataType::INT8: return ACL_INT8;
    case DataType::INT16: return ACL_INT16;
    case DataType::INT32: return ACL_INT32;
    }
    throw std::invalid_argument("Unsupported Ascend dtype");
  }

  struct Tensor {
    aclTensor* value;
    Tensor(const void* data, aclDataType dtype, Shape shape, Shape strides = {}, aclFormat format = ACL_FORMAT_ND) {
      Shape storage_shape = shape;
      if (!strides.empty()) {
        int64_t extent = 1;
        for (size_t i=0;i<shape.size();++i) extent += (shape[i]-1)*strides[i];
        storage_shape = {extent};
      }
      if (strides.empty()) {
        strides.resize(shape.size());
        int64_t stride = 1;
        for (size_t i = shape.size(); i > 0; --i) {
          strides[i-1] = stride;
          stride *= shape[i-1];
        }
      }
      value = aclCreateTensor(shape.data(), shape.size(), dtype, strides.data(), 0,
                              format, storage_shape.data(), storage_shape.size(), const_cast<void*>(data));
      if (!value) throw std::runtime_error("aclCreateTensor failed");
    }
    Tensor(const void* data, DataType dtype, Shape shape, Shape strides = {}, aclFormat format = ACL_FORMAT_ND)
      : Tensor(data, acl_type(dtype), std::move(shape), std::move(strides), format) {}
    explicit Tensor(const StorageView& view) : Tensor(view.buffer(), view.dtype(), view.shape()) {}
    ~Tensor() { if (value) aclDestroyTensor(value); }
    Tensor(const Tensor&) = delete;
    Tensor& operator=(const Tensor&) = delete;
    operator aclTensor*() const { return value; }
  };

  struct IntArray {
    aclIntArray* value;
    explicit IntArray(const Shape& values) : value(aclCreateIntArray(values.data(), values.size())) {
      if (!value) throw std::runtime_error("aclCreateIntArray failed");
    }
    ~IntArray() { aclDestroyIntArray(value); }
    IntArray(const IntArray&) = delete;
    operator const aclIntArray*() const { return value; }
  };

  struct Scalar {
    aclScalar* value;
    template<typename T> explicit Scalar(T number)
      : value(aclCreateScalar(&number, acl_type(DataTypeToEnum<T>::value))) {
      if (!value) throw std::runtime_error("aclCreateScalar failed");
    }
    ~Scalar() { aclDestroyScalar(value); }
    Scalar(const Scalar&) = delete;
    operator const aclScalar*() const { return value; }
  };
} }

// Executor lifetime follows the CANN two-stage API. Scratch is per-worker stream.
#define ACLNN_RUN(NAME, ...) do { \
  const auto execution_stream = ::ctranslate2::ascend::stream(); \
  uint64_t workspace_size = 0; \
  aclOpExecutor* executor = nullptr; \
  ASCEND_CHECK(NAME##GetWorkspaceSize(__VA_ARGS__, &workspace_size, &executor)); \
  ASCEND_CHECK(NAME(::ctranslate2::ascend::workspace(workspace_size, execution_stream), workspace_size, \
                    executor, execution_stream)); \
} while (false)
