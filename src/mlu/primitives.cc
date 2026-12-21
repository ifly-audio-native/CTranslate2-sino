// Native MLU primitives. Unsupported model features fail explicitly.
#include "ctranslate2/primitives.h"
#include "mlu/runtime.h"
#include "utils.h"
#include <cmath>
#include <type_traits>

namespace ctranslate2 {
  template <typename T> static T mlu_reduce_scalar(const T *array, dim_t size, cnnlReduceOp_t op) {
    if (!size)
      throw std::invalid_argument("Cannot reduce an empty MLU array");
    mlu::Buffer result(sizeof(T));
    mlu::reduce(mlu::dtype<T>(), array, {size}, result.data(), {1}, {0}, op);
    T value;
    mlu::copy_bytes(result.data(), &value, sizeof(T), Device::MLU, Device::CPU);
    return value;
  }
  template <typename T>
  static void mlu_minmax(const T *a, dim_t a_size, const T *b, dim_t size, T *c, bool maximum) {
    if (!size)
      return;
    mlu::Tensor ad(mlu::dtype<T>(), {a_size}), bd(mlu::dtype<T>(), {size}),
        cd(mlu::dtype<T>(), {size});
    size_t bytes = 0;
    if (maximum)
      CNNL_CHECK(cnnlGetMaximumWorkspaceSize(mlu::handle(), cd, &bytes));
    else
      CNNL_CHECK(cnnlGetMinimumWorkspaceSize(mlu::handle(), cd, &bytes));
    mlu::Buffer workspace(bytes);
    if (maximum)
      CNNL_CHECK(cnnlMaximum(mlu::handle(), ad, a, bd, b, cd, c, workspace.data(), bytes));
    else
      CNNL_CHECK(cnnlMinimum(mlu::handle(), ad, a, bd, b, cd, c, workspace.data(), bytes));
  }
  template <> template <typename T> T primitives<Device::MLU>::at(const T *x, dim_t index) {
    T value;
    mlu::copy_bytes(x + index, &value, sizeof(T), Device::MLU, Device::CPU);
    return value;
  }

  template <> template <typename T> void primitives<Device::MLU>::fill(T *x, T a, dim_t size) {
    mlu::fill(mlu::dtype<T>(), x, &a, size);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::strided_fill(T *x, T a, dim_t inc_x, dim_t size) {
    mlu::fill(mlu::dtype<T>(), x, &a, size, inc_x);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::indexed_fill(T *x, T a, const int32_t *indices, dim_t num_indices) {
    if (!num_indices)
      return;
    // The primitive interface does not carry the destination length. Read the
    // small index vector to establish a safe descriptor bound, then issue one
    // device-side index fill instead of one launch per suppressed token.
    std::vector<int32_t> host_indices(num_indices);
    mlu::copy_bytes(indices, host_indices.data(), num_indices * sizeof(int32_t), Device::MLU,
                   Device::CPU);
    int32_t maximum = 0;
    for (auto value : host_indices) {
      if (value < 0)
        throw std::invalid_argument("Negative indexed_fill offset");
      maximum = std::max(maximum, value);
    }
    mlu::Tensor target(mlu::dtype<T>(), {dim_t(maximum) + 1});
    mlu::Tensor ids(CNNL_DTYPE_INT32, {num_indices, 1}), values(mlu::dtype<T>(), {num_indices});
    mlu::Buffer updates(num_indices * sizeof(T));
    mlu::fill(mlu::dtype<T>(), updates.data(), &a, num_indices);
    // IndexFill's host-value kernel dominates dense token masks on this SDK.
    // Scatter writes only the selected offsets, including repeated indices.
    CNNL_CHECK(cnnlScatterNd_v2(mlu::handle(), CNNL_SCATTERND_UPDATE, ids, indices,
                                values, updates.data(), target, x, target, x));
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::copy(const T *x, T *y, dim_t size) {
    mlu::copy_bytes(x, y, size * sizeof(T), Device::MLU, Device::MLU);
  }

  template <>
  template <typename U, typename V>
  void primitives<Device::MLU>::convert(const U *x, V *y, dim_t size) {
    if (!size)
      return;
    mlu::Tensor input(mlu::dtype<U>(), {size}), output(mlu::dtype<V>(), {size});
    cnnlCastDataType_t mode;
    if constexpr (std::is_same<U, float>::value && std::is_same<V, float16_t>::value)
      mode = CNNL_CAST_FLOAT_TO_HALF;
    else if constexpr (std::is_same<U, float16_t>::value && std::is_same<V, float>::value)
      mode = CNNL_CAST_HALF_TO_FLOAT;
    else
      throw std::runtime_error("MLU BF16 conversion is not enabled");
    CNNL_CHECK(cnnlCastDataType(mlu::handle(), input, x, mode, output, y));
  }

  template <>
  template <>
  void primitives<Device::MLU>::convert(const float16_t *x, bfloat16_t *y, dim_t size) {
    throw std::runtime_error("MLU primitive not implemented: convert");
  }

  template <>
  template <>
  void primitives<Device::MLU>::convert(const bfloat16_t *x, float16_t *y, dim_t size) {
    throw std::runtime_error("MLU primitive not implemented: convert");
  }

  template <> template <typename T> T primitives<Device::MLU>::sum(const T *array, dim_t size) {
    return mlu_reduce_scalar(array, size, CNNL_REDUCE_ADD);
  }

  template <>
  template <typename T>
  dim_t primitives<Device::MLU>::max_element(const T *array, dim_t size) {
    mlu::Buffer value(sizeof(T)), indices(sizeof(int32_t));
    mlu::reduce(mlu::dtype<T>(), array, {size}, value.data(), {1}, {0}, CNNL_REDUCE_MAX,
                indices.data());
    int32_t index;
    mlu::copy_bytes(indices.data(), &index, sizeof(index), Device::MLU, Device::CPU);
    return index;
  }

  template <> template <typename T> T primitives<Device::MLU>::max(const T *array, dim_t size) {
    return mlu_reduce_scalar(array, size, CNNL_REDUCE_MAX);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::add(T a, const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Buffer scalar(sizeof(T));
    mlu::fill(mlu::dtype<T>(), scalar.data(), &a, 1);
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_ADD, scalar.data(), {1}, x, {size}, y, {size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::add(const T *a, const T *b, T *c, dim_t size) {
    if (!size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_ADD, a, {size}, b, {size}, c, {size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::add_batch_broadcast(const T *a, const T *b, T *c, dim_t a_size,
                                                    dim_t b_size) {
    if (!b_size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_ADD, a, {1, a_size}, b, {b_size / a_size, a_size},
                c, {b_size / a_size, a_size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::add_depth_broadcast(const T *a, const T *b, T *c, dim_t a_size,
                                                    dim_t b_size) {
    if (!b_size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_ADD, a, {a_size, 1}, b, {a_size, b_size / a_size},
                c, {a_size, b_size / a_size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::add_block_broadcast(const T *a, const T *b, T *c, dim_t block,
                                                    dim_t a_size, dim_t b_size) {
    if (!b_size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_ADD, a, {1, a_size, 1}, b,
                {b_size / (a_size * block), a_size, block}, c,
                {b_size / (a_size * block), a_size, block});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::sub(const T *a, const T *b, T *c, dim_t size) {
    if (!size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_SUB, a, {size}, b, {size}, c, {size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::min(T a, const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Buffer scalar(sizeof(T));
    mlu::fill(mlu::dtype<T>(), scalar.data(), &a, 1);
    mlu_minmax(static_cast<const T *>(scalar.data()), 1, x, size, y, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::min(const T *a, const T *b, T *c, dim_t size) {
    mlu_minmax(a, size, b, size, c, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::max(T a, const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Buffer scalar(sizeof(T));
    mlu::fill(mlu::dtype<T>(), scalar.data(), &a, 1);
    mlu_minmax(static_cast<const T *>(scalar.data()), 1, x, size, y, true);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::max(const T *a, const T *b, T *c, dim_t size) {
    mlu_minmax(a, size, b, size, c, true);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::mul(T a, const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Buffer scalar(sizeof(T));
    mlu::fill(mlu::dtype<T>(), scalar.data(), &a, 1);
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_MUL, scalar.data(), {1}, x, {size}, y, {size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::mul(const T *a, const T *b, T *c, dim_t size) {
    if (!size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_MUL, a, {size}, b, {size}, c, {size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::mul_batch_broadcast(const T *a, const T *b, T *c, dim_t a_size,
                                                    dim_t b_size) {
    if (!b_size)
      return;
    mlu::binary(mlu::dtype<T>(), CNNL_OP_TENSOR_MUL, a, {1, a_size}, b, {b_size / a_size, a_size},
                c, {b_size / a_size, a_size});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::relu(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_RELU, x, y, size, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::gelu(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_GELU, x, y, size, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::gelu_tanh(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_GELU, x, y, size, true);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::gelu_sigmoid(const T *x, T *y, dim_t size) {
    throw std::runtime_error("MLU primitive not implemented: gelu_sigmoid");
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::sigmoid(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_SIGMOID, x, y, size, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::swish(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_SILU, x, y, size, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::penalize_previous_tokens(T *scores, const T *previous_scores,
                                                         const int32_t *previous_ids, T penalty,
                                                         dim_t batch_size, dim_t length,
                                                         dim_t vocabulary_size) {
    throw std::runtime_error("MLU primitive not implemented: penalize_previous_tokens");
  }

  template <>
  void primitives<Device::MLU>::prepare_length_mask(const int32_t *lengths, dim_t batch_size,
                                                    dim_t num_heads, dim_t num_queries,
                                                    bool mask_future, bool multi_query,
                                                    int32_t *mask) {
    std::vector<int32_t> host_lengths(batch_size), host_mask(batch_size * num_heads * num_queries);
    mlu::copy_bytes(lengths, host_lengths.data(), batch_size * sizeof(int32_t), Device::MLU,
                   Device::CPU);
    for (dim_t b = 0; b < batch_size; ++b)
      for (dim_t i = 0; i < num_heads * num_queries; ++i)
        host_mask[b * num_heads * num_queries + i] =
            mask_future ? std::min(host_lengths[b],
                                   int32_t((multi_query ? i / num_heads : i % num_queries) + 1))
                        : host_lengths[b];
    mlu::copy_bytes(host_mask.data(), mask, host_mask.size() * sizeof(int32_t), Device::CPU,
                   Device::MLU);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::transpose_2d(const T *a, const dim_t *dims, T *b) {
    mlu::transpose(mlu::dtype<T>(), a, b, Shape(dims, dims + 2), {1, 0});
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::transpose_3d(const T *a, const dim_t *dims, const dim_t *perm,
                                             T *b) {
    mlu::transpose(mlu::dtype<T>(), a, b, Shape(dims, dims + 3), Shape(perm, perm + 3));
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::transpose_4d(const T *a, const dim_t *dims, const dim_t *perm,
                                             T *b) {
    mlu::transpose(mlu::dtype<T>(), a, b, Shape(dims, dims + 4), Shape(perm, perm + 4));
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm(bool a_is_packed, bool b_is_packed, bool transpose_a,
                                     bool transpose_b, dim_t m, dim_t n, dim_t k, float alpha,
                                     const float *a, dim_t lda, const float *b, dim_t ldb,
                                     float beta, float *c, dim_t ldc, const float *) {
    if (a_is_packed || b_is_packed)
      throw std::invalid_argument("Packed GEMM unsupported on MLU");
    mlu::matmul(mlu::dtype<float>(), transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb, beta,
                c, ldc);
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm(bool a_is_packed, bool b_is_packed, bool transpose_a,
                                     bool transpose_b, dim_t m, dim_t n, dim_t k, float alpha,
                                     const float16_t *a, dim_t lda, const float16_t *b, dim_t ldb,
                                     float beta, float16_t *c, dim_t ldc, const float16_t *) {
    if (a_is_packed || b_is_packed)
      throw std::invalid_argument("Packed GEMM unsupported on MLU");
    mlu::matmul(mlu::dtype<float16_t>(), transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb,
                beta, c, ldc);
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm(bool, bool, bool transpose_a, bool transpose_b, dim_t m,
                                     dim_t n, dim_t k, float alpha, const bfloat16_t *a, dim_t lda,
                                     const bfloat16_t *b, dim_t ldb, float beta, bfloat16_t *c,
                                     dim_t ldc, const bfloat16_t *) {
    throw std::runtime_error("MLU primitive not implemented: gemm");
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm(bool, bool, bool transpose_a, bool transpose_b, dim_t m,
                                     dim_t n, dim_t k, float alpha, const int8_t *a, dim_t lda,
                                     const int8_t *b, dim_t ldb, float beta, int32_t *c, dim_t ldc,
                                     const int32_t *) {
    throw std::runtime_error("MLU primitive not implemented: gemm");
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm_batch_strided(bool transpose_a, bool transpose_b, dim_t m,
                                                   dim_t n, dim_t k, float alpha, const float *a,
                                                   dim_t lda, dim_t stridea, const float *b,
                                                   dim_t ldb, dim_t strideb, float beta, float *c,
                                                   dim_t ldc, dim_t stridec, dim_t batch_size) {
    mlu::matmul(mlu::dtype<float>(), transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb, beta,
                c, ldc, batch_size, stridea, strideb, stridec);
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm_batch_strided(bool transpose_a, bool transpose_b, dim_t m,
                                                   dim_t n, dim_t k, float alpha,
                                                   const float16_t *a, dim_t lda, dim_t stridea,
                                                   const float16_t *b, dim_t ldb, dim_t strideb,
                                                   float beta, float16_t *c, dim_t ldc,
                                                   dim_t stridec, dim_t batch_size) {
    mlu::matmul(mlu::dtype<float16_t>(), transpose_a, transpose_b, m, n, k, alpha, a, lda, b, ldb,
                beta, c, ldc, batch_size, stridea, strideb, stridec);
  }

  template <>
  template <>
  void primitives<Device::MLU>::gemm_batch_strided(bool transpose_a, bool transpose_b, dim_t m,
                                                   dim_t n, dim_t k, float alpha,
                                                   const bfloat16_t *a, dim_t lda, dim_t stridea,
                                                   const bfloat16_t *b, dim_t ldb, dim_t strideb,
                                                   float beta, bfloat16_t *c, dim_t ldc,
                                                   dim_t stridec, dim_t batch_size) {
    throw std::runtime_error("MLU primitive not implemented: gemm_batch_strided");
  }

  template <>
  template <typename T>
  float primitives<Device::MLU>::logsumexp(const T *x, dim_t size) {
    const T max_value = max(x, size);
    mlu::Buffer temp(size * sizeof(T));
    auto *values = static_cast<T *>(temp.data());
    add(T(-float(max_value)), x, values, size);
    exp(values, values, size);
    return std::log(float(sum(values, size))) + float(max_value);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::sin(const T *x, T *y, dim_t size) {
    throw std::runtime_error("MLU primitive not implemented: sin");
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::cos(const T *x, T *y, dim_t size) {
    throw std::runtime_error("MLU primitive not implemented: cos");
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::tanh(const T *x, T *y, dim_t size) {
    mlu::activation(mlu::dtype<T>(), CNNL_ACTIVATION_TANH, x, y, size, false);
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::exp(const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Tensor desc(mlu::dtype<T>(), {size});
    CNNL_CHECK(cnnlExp(mlu::handle(), desc, x, desc, y));
  }

  template <>
  template <typename T>
  void primitives<Device::MLU>::log(const T *x, T *y, dim_t size) {
    if (!size)
      return;
    mlu::Tensor desc(mlu::dtype<T>(), {size});
    CNNL_CHECK(cnnlLog(mlu::handle(), CNNL_LOG_E, desc, x, desc, y));
  }

  template <>
  template <typename T>
  void cross_device_primitives<Device::CPU, Device::MLU>::copy(const T *x, T *y, dim_t size) {
    mlu::copy_bytes(x, y, size * sizeof(T), Device::CPU, Device::MLU);
  }

  template <>
  template <typename T>
  void cross_device_primitives<Device::MLU, Device::CPU>::copy(const T *x, T *y, dim_t size) {
    mlu::copy_bytes(x, y, size * sizeof(T), Device::MLU, Device::CPU);
  }

  template void primitives<Device::MLU>::convert(const float *, float16_t *, dim_t);
  template void primitives<Device::MLU>::convert(const float16_t *, float *, dim_t);
  template void primitives<Device::MLU>::convert(const float *, bfloat16_t *, dim_t);
  template void primitives<Device::MLU>::convert(const bfloat16_t *, float *, dim_t);

#define DECLARE_IMPL(T)                                                                            \
  template T primitives<Device::MLU>::at(const T *x, dim_t index);                                 \
  template void primitives<Device::MLU>::fill(T *x, T a, dim_t size);                              \
  template void primitives<Device::MLU>::strided_fill(T *x, T a, dim_t inc_x, dim_t size);         \
  template void primitives<Device::MLU>::indexed_fill(T *, T, const int32_t *, dim_t);             \
  template void primitives<Device::MLU>::copy<T>(const T *x, T *y, dim_t size);                    \
  template T primitives<Device::MLU>::sum(const T *array, dim_t size);                             \
  template dim_t primitives<Device::MLU>::max_element(const T *array, dim_t size);                 \
  template T primitives<Device::MLU>::max(const T *array, dim_t size);                             \
  template void primitives<Device::MLU>::add(T a, const T *x, T *y, dim_t size);                   \
  template void primitives<Device::MLU>::add(const T *a, const T *b, T *c, dim_t size);            \
  template void primitives<Device::MLU>::add_batch_broadcast(const T *a, const T *b, T *c,         \
                                                             dim_t a_size, dim_t b_size);          \
  template void primitives<Device::MLU>::add_depth_broadcast(const T *a, const T *b, T *c,         \
                                                             dim_t a_size, dim_t b_size);          \
  template void primitives<Device::MLU>::add_block_broadcast(                                      \
      const T *a, const T *b, T *c, dim_t block, dim_t a_size, dim_t b_size);                      \
  template void primitives<Device::MLU>::sub(const T *a, const T *b, T *c, dim_t size);            \
  template void primitives<Device::MLU>::min(T a, const T *x, T *y, dim_t size);                   \
  template void primitives<Device::MLU>::min(const T *a, const T *b, T *c, dim_t size);            \
  template void primitives<Device::MLU>::max(T a, const T *x, T *y, dim_t size);                   \
  template void primitives<Device::MLU>::max(const T *a, const T *b, T *c, dim_t size);            \
  template void primitives<Device::MLU>::mul(T a, const T *x, T *y, dim_t size);                   \
  template void primitives<Device::MLU>::mul(const T *a, const T *b, T *c, dim_t size);            \
  template void primitives<Device::MLU>::mul_batch_broadcast(const T *a, const T *b, T *c,         \
                                                             dim_t a_size, dim_t b_size);          \
  template void primitives<Device::MLU>::penalize_previous_tokens(T *, const T *, const int32_t *, \
                                                                  T, dim_t, dim_t, dim_t);         \
  template void primitives<Device::MLU>::transpose_2d(const T *a, const dim_t *dims, T *b);        \
  template void primitives<Device::MLU>::transpose_3d(const T *a, const dim_t *dims,               \
                                                      const dim_t *perm, T *b);                    \
  template void primitives<Device::MLU>::transpose_4d(const T *a, const dim_t *dims,               \
                                                      const dim_t *perm, T *b);                    \
  template void cross_device_primitives<Device::CPU, Device::MLU>::copy<T>(const T *, T *, dim_t); \
  template void cross_device_primitives<Device::MLU, Device::CPU>::copy<T>(const T *, T *, dim_t);

  DECLARE_ALL_TYPES(DECLARE_IMPL)

#define DECLARE_FLOAT_IMPL(T)                                                                      \
  template void primitives<Device::MLU>::relu(const T *, T *, dim_t);                              \
  template void primitives<Device::MLU>::gelu(const T *, T *, dim_t);                              \
  template void primitives<Device::MLU>::gelu_tanh(const T *, T *, dim_t);                         \
  template void primitives<Device::MLU>::gelu_sigmoid(const T *, T *, dim_t);                      \
  template void primitives<Device::MLU>::sigmoid(const T *, T *, dim_t);                           \
  template void primitives<Device::MLU>::swish(const T *, T *, dim_t);                             \
  template float primitives<Device::MLU>::logsumexp(const T *, dim_t);                             \
  template void primitives<Device::MLU>::sin(const T *, T *, dim_t);                               \
  template void primitives<Device::MLU>::cos(const T *, T *, dim_t);                               \
  template void primitives<Device::MLU>::tanh(const T *, T *, dim_t);                              \
  template void primitives<Device::MLU>::exp(const T *, T *, dim_t);                               \
  template void primitives<Device::MLU>::log(const T *, T *, dim_t);

  DECLARE_FLOAT_IMPL(float)
  DECLARE_FLOAT_IMPL(float16_t)
  DECLARE_FLOAT_IMPL(bfloat16_t)

} // namespace ctranslate2
