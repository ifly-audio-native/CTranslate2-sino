#include "utils.h"
#include "env.h"
#include "runtime.h"
#include <map>
#include <memory>
#include <optional>
#include <tuple>

namespace ctranslate2 {
  namespace mlu {
    int checked_dim(dim_t value) {
      if (value < 0 || value > std::numeric_limits<int>::max())
        throw std::invalid_argument("MLU tensor dimension exceeds the SDK range");
      return static_cast<int>(value);
    }
    cnnlDataType_t dtype(DataType type) {
      switch (type) {
      case DataType::FLOAT32:
        return CNNL_DTYPE_FLOAT;
      case DataType::FLOAT16:
        return CNNL_DTYPE_HALF;
      case DataType::BFLOAT16:
        return CNNL_DTYPE_BFLOAT16;
      case DataType::INT8:
        return CNNL_DTYPE_INT8;
      case DataType::INT16:
        return CNNL_DTYPE_INT16;
      case DataType::INT32:
        return CNNL_DTYPE_INT32;
      }
      throw std::invalid_argument("Invalid MLU dtype");
    }
    Tensor::Tensor(cnnlDataType_t type, const Shape &shape, const Shape &strides) {
      std::vector<int> dims;
      for (auto dim : shape)
        dims.push_back(checked_dim(dim));
      if (dims.empty())
        dims.push_back(1);
      CNNL_CHECK(cnnlCreateTensorDescriptor(&_desc));
      try {
        if (strides.empty())
          CNNL_CHECK(
              cnnlSetTensorDescriptor(_desc, CNNL_LAYOUT_ARRAY, type, dims.size(), dims.data()));
        else {
          if (strides.size() != shape.size())
            throw std::invalid_argument("MLU stride rank mismatch");
          std::vector<int> converted;
          for (auto value : strides)
            converted.push_back(checked_dim(value));
          CNNL_CHECK(cnnlSetTensorDescriptorEx(_desc, CNNL_LAYOUT_ARRAY, type, dims.size(),
                                               dims.data(), converted.data()));
        }
      } catch (...) {
        cnnlDestroyTensorDescriptor(_desc);
        throw;
      }
    }
    void fill(cnnlDataType_t type, void *dst, const void *value, dim_t size, dim_t stride) {
      if (!size)
        return;
      Tensor desc(type, {size}, stride == 1 ? Shape{} : Shape{stride});
      CNNL_CHECK(cnnlFill_v3(handle(), CNNL_POINTER_MODE_HOST, value, desc, dst));
    }
    void copy_tensor(const Tensor &src_desc, const void *src, const Tensor &dst_desc, void *dst) {
      size_t bytes = 0;
      CNNL_CHECK(cnnlGetCopyWorkspaceSize(handle(), src_desc, dst_desc, &bytes));
      Buffer workspace(bytes);
      CNNL_CHECK(cnnlCopy_v2(handle(), src_desc, src, dst_desc, dst, workspace.data(), bytes));
    }
    void copy_rows(cnnlDataType_t type, dim_t rows, dim_t width, dim_t src_stride,
                   dim_t dst_stride, const void* src, void* dst) {
      static const bool cache_descriptors = read_bool_from_env("CT2_MLU_CACHE_COPY_ROWS");
      auto strides = [](dim_t stride) { return stride ? Shape{stride, 1} : Shape{}; };
      if (!cache_descriptors) {
        Tensor from(type, {rows, width}, strides(src_stride));
        Tensor to(type, {rows, width}, strides(dst_stride));
        copy_tensor(from, src, to, dst);
        return;
      }

      struct CopyPlan {
        Tensor from;
        Tensor to;
        size_t workspace_bytes = 0;
      };
      using Key = std::tuple<int, cnnlDataType_t, dim_t, dim_t, dim_t, dim_t>;
      static thread_local std::map<Key, std::unique_ptr<CopyPlan>> plans;
      const Key key{current_device(), type, rows, width, src_stride, dst_stride};
      const auto cnnl_handle = handle();
      auto entry = plans.find(key);
      if (entry == plans.end()) {
        auto plan = std::unique_ptr<CopyPlan>(new CopyPlan{
            Tensor(type, {rows, width}, strides(src_stride)),
            Tensor(type, {rows, width}, strides(dst_stride))});
        CNNL_CHECK(cnnlGetCopyWorkspaceSize(cnnl_handle, plan->from, plan->to,
                                           &plan->workspace_bytes));
        // Decoder history grows each step, so this cache must stay bounded.
        if (plans.size() >= 1024)
          plans.clear();
        entry = plans.emplace(key, std::move(plan)).first;
      }
      const auto& plan = *entry->second;
      Buffer workspace(plan.workspace_bytes);
      CNNL_CHECK(cnnlCopy_v2(cnnl_handle, plan.from, src, plan.to, dst,
                            workspace.data(), plan.workspace_bytes));
    }
    void transpose(cnnlDataType_t type, const void *src, void *dst, const Shape &shape,
                   const Shape &perm) {
      if (shape.size() != perm.size())
        throw std::invalid_argument("MLU transpose rank mismatch");
      Shape out_shape;
      std::vector<int> converted;
      for (auto axis : perm) {
        if (axis < 0 || axis >= static_cast<dim_t>(shape.size()))
          throw std::invalid_argument("Invalid transpose axis");
        converted.push_back(axis);
        out_shape.push_back(shape[axis]);
      }
      Tensor input(type, shape), output(type, out_shape);
      cnnlTransposeDescriptor_t desc;
      CNNL_CHECK(cnnlCreateTransposeDescriptor(&desc));
      try {
        CNNL_CHECK(cnnlSetTransposeDescriptor(desc, perm.size(), converted.data()));
        size_t bytes = 0;
        CNNL_CHECK(cnnlGetTransposeWorkspaceSize(handle(), input, desc, &bytes));
        Buffer workspace(bytes);
        CNNL_CHECK(
            cnnlTranspose_v2(handle(), desc, input, src, output, dst, workspace.data(), bytes));
      } catch (...) {
        cnnlDestroyTransposeDescriptor(desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyTransposeDescriptor(desc));
    }
    void binary(cnnlDataType_t type, cnnlOpTensorDesc_t op, const void *a, const Shape &a_shape,
                const void *b, const Shape &b_shape, void *output, const Shape &output_shape,
                float a_scale, float b_scale) {
      Tensor ad(type, a_shape), bd(type, b_shape), cd(type, output_shape);
      cnnlOpTensorDescriptor_t desc;
      CNNL_CHECK(cnnlCreateOpTensorDescriptor(&desc));
      try {
        const auto compute = type == CNNL_DTYPE_INT32 ? CNNL_DTYPE_INT32 : CNNL_DTYPE_FLOAT;
        CNNL_CHECK(cnnlSetOpTensorDescriptor(desc, op, compute, CNNL_PROPAGATE_NAN));
        size_t bytes = 0;
        CNNL_CHECK(cnnlGetOpTensorWorkspaceSize(handle(), ad, bd, cd, &bytes));
        Buffer workspace(bytes);
        float beta = 0;
        if (type == CNNL_DTYPE_INT32) {
          const int32_t ia = a_scale, ib = b_scale, izero = 0;
          CNNL_CHECK(cnnlOpTensor(handle(), desc, &ia, ad, a, &ib, bd, b, workspace.data(), bytes,
                                  &izero, cd, output));
        } else {
          CNNL_CHECK(cnnlOpTensor(handle(), desc, &a_scale, ad, a, &b_scale, bd, b,
                                  workspace.data(), bytes, &beta, cd, output));
        }
      } catch (...) {
        cnnlDestroyOpTensorDescriptor(desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyOpTensorDescriptor(desc));
    }
    void activation(cnnlDataType_t type, cnnlActivationMode_t mode, const void *src, void *dst,
                    dim_t size, bool approximate) {
      if (!size)
        return;
      Tensor desc(type, {size});
      cnnlActivationDescriptor_t activation_desc;
      CNNL_CHECK(cnnlCreateActivationDescriptor(&activation_desc));
      try {
        auto preference = CNNL_COMPUTATION_HIGH_PRECISION;
        CNNL_CHECK(
            cnnlSetActivationDescAttr(activation_desc, CNNL_ACTIVATION_MODE, &mode, sizeof(mode)));
        CNNL_CHECK(cnnlSetActivationDescAttr(activation_desc, CNNL_ACTIVATION_PREFERENCE,
                                             &preference, sizeof(preference)));
        CNNL_CHECK(cnnlSetActivationDescAttr(activation_desc, CNNL_ACTIVATION_APPROXIMATE,
                                             &approximate, sizeof(approximate)));
        float alpha = 1, beta = 0;
        CNNL_CHECK(
            cnnlActivationForward(handle(), activation_desc, &alpha, desc, src, &beta, desc, dst));
      } catch (...) {
        cnnlDestroyActivationDescriptor(activation_desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyActivationDescriptor(activation_desc));
    }
    void reduce(cnnlDataType_t type, const void *src, const Shape &shape, void *dst,
                const Shape &output_shape, std::vector<int> axes, cnnlReduceOp_t op, void *index) {
      Tensor input(type, shape), output(type, output_shape),
          indices(CNNL_DTYPE_INT32, output_shape);
      cnnlReduceDescriptor_t desc;
      CNNL_CHECK(cnnlCreateReduceDescriptor(&desc));
      try {
        CNNL_CHECK(cnnlSetReduceDescriptor_v2(
            desc, axes.data(), axes.size(), op,
            type == CNNL_DTYPE_INT32 ? CNNL_DTYPE_INT32 : CNNL_DTYPE_FLOAT, CNNL_PROPAGATE_NAN,
            index ? CNNL_REDUCE_FLATTENED_INDICES : CNNL_REDUCE_NO_INDICES, CNNL_32BIT_INDICES, 0));
        size_t bytes = 0;
        CNNL_CHECK(cnnlGetReduceOpWorkspaceSize_v2(
            handle(), input, output, index ? (cnnlTensorDescriptor_t)indices : nullptr, desc,
            &bytes));
        Buffer workspace(bytes);
        float alpha = 1, beta = 0;
        CNNL_CHECK(cnnlReduce_v2(handle(), desc, input, src, &alpha, &beta, workspace.data(), bytes,
                                 output, dst, index ? (cnnlTensorDescriptor_t)indices : nullptr,
                                 index));
      } catch (...) {
        cnnlDestroyReduceDescriptor(desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyReduceDescriptor(desc));
    }
    struct MatMulTensors {
      Tensor a;
      Tensor b;
      Tensor c;

      MatMulTensors(cnnlDataType_t type, bool trans_a, bool trans_b, dim_t m, dim_t n,
                    dim_t k, dim_t lda, dim_t ldb, dim_t ldc, dim_t batches,
                    dim_t stride_a, dim_t stride_b, dim_t stride_c)
          : a(type, shape(batches, trans_a ? k : m, trans_a ? m : k),
              strides(batches, stride_a, lda))
          , b(type, shape(batches, trans_b ? n : k, trans_b ? k : n),
              strides(batches, stride_b, ldb))
          , c(type, shape(batches, m, n), strides(batches, stride_c, ldc)) {}

    private:
      static Shape shape(dim_t batches, dim_t rows, dim_t cols) {
        return batches > 1 ? Shape{batches, rows, cols} : Shape{rows, cols};
      }

      static Shape strides(dim_t batches, dim_t batch_stride, dim_t row_stride) {
        return batches > 1 ? Shape{batch_stride, row_stride, 1} : Shape{row_stride, 1};
      }
    };

    struct MatMulPlan {
      cnnlMatMulDescriptor_t desc = nullptr;
      cnnlMatMulAlgo_t algo = nullptr;
      cnnlMatMulHeuristicResult_t heuristic = nullptr;
      size_t workspace_bytes = 0;
      std::optional<MatMulTensors> tensors;
      ~MatMulPlan() {
        if (heuristic)
          cnnlDestroyMatMulHeuristicResult(heuristic);
        if (algo)
          cnnlDestroyMatMulAlgo(algo);
        if (desc)
          cnnlDestroyMatMulDescriptor(desc);
      }
    };
    void matmul(cnnlDataType_t type, bool trans_a, bool trans_b, dim_t m, dim_t n, dim_t k,
                float alpha, const void *a, dim_t lda, const void *b, dim_t ldb, float beta,
                void *c, dim_t ldc, dim_t batches, dim_t stride_a, dim_t stride_b, dim_t stride_c) {
      if (!m || !n || !batches)
        return;
      const bool batch = batches > 1;
      const dim_t a_cols = trans_a ? m : k;
      const dim_t b_cols = trans_b ? k : n;
      // BatchMatMulEx 2.2.1 requires USE_STRIDE=0 for transpose semantics.
      // Pack noncontiguous/zero-stride inputs on device before using it.
      if (batch && (lda != a_cols || ldb != b_cols || ldc != n || stride_a != m * k ||
                    stride_b != k * n || stride_c != m * n)) {
        MatMulTensors strided(type, trans_a, trans_b, m, n, k, lda, ldb, ldc, batches,
                              stride_a, stride_b, stride_c);
        const size_t item_size = type == CNNL_DTYPE_FLOAT ? sizeof(float) : sizeof(float16_t);
        Buffer packed_a(batches * m * k * item_size), packed_b(batches * k * n * item_size),
            packed_c(batches * m * n * item_size);
        Tensor pa(type, {batches, trans_a ? k : m, a_cols}),
            pb(type, {batches, trans_b ? n : k, b_cols}), pc(type, {batches, m, n});
        copy_tensor(strided.a, a, pa, packed_a.data());
        copy_tensor(strided.b, b, pb, packed_b.data());
        if (beta != 0)
          copy_tensor(strided.c, c, pc, packed_c.data());
        matmul(type, trans_a, trans_b, m, n, k, alpha, packed_a.data(), a_cols, packed_b.data(),
               b_cols, beta, packed_c.data(), n, batches, m * k, k * n, m * n);
        copy_tensor(pc, packed_c.data(), strided.c, c);
        return;
      }
      // The existing plan key already includes the device and every tensor
      // dimension and stride. Reuse descriptors only on its owning thread.
      static const bool cache_tensors = read_bool_from_env("CT2_MLU_CACHE_MATMUL_TENSORS");
      auto make_tensors = [&](std::optional<MatMulTensors>& result) {
        result.emplace(type, trans_a, trans_b, m, n, k, lda, ldb, ldc, batches,
                       stride_a, stride_b, stride_c);
      };
      std::optional<MatMulTensors> temporary_tensors;
      if (!cache_tensors)
        make_tensors(temporary_tensors);
      int device;
      MLU_CHECK(cnrtGetDevice(&device));
      using Key = std::tuple<int, cnnlDataType_t, bool, bool, dim_t, dim_t, dim_t, dim_t, dim_t,
                             dim_t, dim_t, dim_t, dim_t, dim_t, float, float>;
      const Key key{device, type, trans_a, trans_b,  m,        n,        k,     lda,
                    ldb,    ldc,  batches, stride_a, stride_b, stride_c, alpha, beta};
      static thread_local std::map<Key, std::unique_ptr<MatMulPlan>> plans;
      auto found = plans.find(key);
      if (found == plans.end()) {
        auto created = std::make_unique<MatMulPlan>();
        if (cache_tensors)
          make_tensors(created->tensors);
        const auto& [ad, bd, cd] = cache_tensors ? *created->tensors : *temporary_tensors;
        CNNL_CHECK(cnnlCreateMatMulDescriptor(&created->desc));
        CNNL_CHECK(cnnlCreateMatMulAlgo(&created->algo));
        CNNL_CHECK(cnnlCreateMatMulHeuristicResult(&created->heuristic));
        auto compute = CNNL_DTYPE_FLOAT;
        int ta = trans_a, tb = trans_b, use_beta = beta != 0, no = 0, use_stride = batch ? 0 : 1;
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_DESC_COMPUTE_TYPE, &compute,
                                         sizeof(compute)));
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_USE_BETA, &use_beta,
                                         sizeof(use_beta)));
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_ALLOW_TF32, &no, sizeof(no)));
        CNNL_CHECK(cnnlSetMatMulDescAttr(created->desc, CNNL_MATMUL_USE_STRIDE, &use_stride,
                                         sizeof(use_stride)));
        int returned = 0;
        if (batch) {
          CNNL_CHECK(cnnlGetBatchMatMulExAlgoHeuristic(handle(), created->desc, ad, bd, cd, nullptr,
                                                       1, &created->heuristic, &returned));
          CNNL_CHECK(cnnlGetBatchMatMulExHeuristicResult(created->heuristic, created->algo,
                                                         &created->workspace_bytes));
        } else {
          CNNL_CHECK(cnnlGetMatMulAlgoHeuristic(handle(), created->desc, ad, bd, cd, cd, nullptr, 1,
                                                &created->heuristic, &returned));
          CNNL_CHECK(cnnlGetMatMulHeuristicResult(created->heuristic, created->algo,
                                                  &created->workspace_bytes));
        }
        // CNNL 2.2.1 BatchMatMulEx returns a usable result but leaves the
        // return count at zero. Validate both API statuses and the result
        // extraction above; do not reject that version's valid batch plan.
        if (!batch && returned != 1)
          throw std::runtime_error("CNNL returned no GEMM algorithm");
        // Decoder K varies per token. Bound descriptor cache growth while
        // retaining the common projection plans and a recent shape window.
        if (plans.size() >= 2048)
          plans.clear();
        found = plans.emplace(key, std::move(created)).first;
      }
      auto &plan = *found->second;
      const auto& [ad, bd, cd] = cache_tensors ? *plan.tensors : *temporary_tensors;
      Buffer workspace(plan.workspace_bytes);
      if (batch)
        CNNL_CHECK(cnnlBatchMatMulEx(handle(), plan.desc, plan.algo, &alpha, ad, a, bd, b, &beta,
                                     cd, c, workspace.data(), plan.workspace_bytes));
      else
        CNNL_CHECK(cnnlMatMul_v2(handle(), plan.desc, plan.algo, &alpha, ad, a, bd, b, &beta, cd, c,
                                 workspace.data(), plan.workspace_bytes, cd, c));
    }
  } // namespace mlu
} // namespace ctranslate2
