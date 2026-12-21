#include "ctranslate2/ops/fused_attention.h"

#include <memory>
#include <aclnnop/aclnn_incre_flash_attention_v4.h>
#include <aclnnop/aclnn_prompt_flash_attention_v3.h>

#include "env.h"
#include "tensor.h"

namespace ctranslate2 {
  namespace ops {

    namespace {
      using TensorList = std::unique_ptr<aclTensorList, decltype(&aclDestroyTensorList)>;

      TensorList single_tensor_list(ascend::Tensor& tensor) {
        const aclTensor* descriptor = tensor.value;
        TensorList list(aclCreateTensorList(&descriptor, 1), aclDestroyTensorList);
        if (!list)
          throw std::runtime_error("aclCreateTensorList failed");
        tensor.value = nullptr;  // The list now owns the descriptor.
        return list;
      }
    }

    template<>
    bool FusedAttention::compute<Device::ASCEND>(
        const StorageView& queries, const StorageView& keys, const StorageView& values,
        const StorageView* values_lengths, float scale, bool interleaved_queries,
        StorageView& output) const {
      static const std::string mode = read_string_from_env("CT2_ASCEND_FUSED_ATTENTION");
      if (mode != "encoder" && mode != "all")
        return false;
      if (values_lengths || interleaved_queries || queries.dtype() != DataType::FLOAT16
          || keys.dtype() != queries.dtype() || values.dtype() != queries.dtype()
          || queries.rank() != 4 || keys.rank() != 4 || keys.shape() != values.shape()
          || queries.dim(0) != keys.dim(0) || queries.dim(1) != keys.dim(1)
          || queries.dim(3) != keys.dim(3) || queries.empty() || keys.empty())
        return false;

      const auto query_length = queries.dim(2);
      const auto key_length = keys.dim(2);
      const auto width = queries.dim(3);
      if (width % 16 != 0 || width > 128 || query_length > 1500 || key_length > 1500
          || (query_length == 1 ? mode != "all" : query_length != key_length))
        return false;

      output.resize_as(queries);
      ascend::Tensor query(queries), key(keys), value(values), context(output);
      const auto heads = queries.dim(1);
      char layout[] = "BNSD";
      if (query_length == 1) {
        auto key_list = single_tensor_list(key);
        auto value_list = single_tensor_list(value);
        ACLNN_RUN(aclnnIncreFlashAttentionV4,
                  query, key_list.get(), value_list.get(), nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, heads, scale, layout, heads,
                  /*blockSize=*/0, /*innerPrecise=*/0, context);
      } else {
        ACLNN_RUN(aclnnPromptFlashAttentionV3,
                  query, key, value, nullptr, nullptr, nullptr, nullptr,
                  nullptr, nullptr, nullptr, nullptr, nullptr,
                  heads, scale, key_length, key_length, layout, heads,
                  /*sparseMode=*/0, /*innerPrecise=*/0, context);
      }
      return true;
    }

    template<>
    bool FusedAttention::supports_interleaved_queries<Device::ASCEND>(DataType) const {
      return false;
    }

  }
}
