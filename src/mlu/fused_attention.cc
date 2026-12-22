#include "ctranslate2/ops/fused_attention.h"

#include <cnnl_extra.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <map>
#include <numeric>
#include <tuple>
#include <vector>

#include "env.h"
#include "mlu/runtime.h"
#include "utils.h"

namespace ctranslate2::mlu {
  namespace {
    std::atomic<uint64_t> self_calls{0};
    std::atomic<uint64_t> cross_calls{0};
    std::atomic<uint64_t> encoder_calls{0};

    struct VendorFlashPlan {
      VendorFlashPlan(cnnlHandle_t handle, dim_t batch, dim_t heads, dim_t time, dim_t length)
        : query(CNNL_DTYPE_HALF, {batch, heads, time, 64})
        , keys(CNNL_DTYPE_HALF, {batch, heads, length, 64})
        , log_sum_exp(CNNL_DTYPE_FLOAT, Shape{heads, batch * time}) {
        CNNL_CHECK(cnnlCreateFlashAttentionDescriptor(&descriptor));
        try {
          CNNL_CHECK(cnnlSetFlashAttentionDescriptor_v2(
              descriptor, CNNL_DTYPE_FLOAT, CNNL_COMPUTATION_HIGH_PRECISION,
              CNNL_ATTN_MASK_NONE, CNNL_ATTN_TENSOR_LAYOUT_B_HN_S_HS,
              false, false, false, checked_dim(time),
              checked_dim(length), 0.f, 0.125f));
          CNNL_CHECK(cnnlGetFlashAttentionForwardWorkspaceSize_v3(
              handle, descriptor, query, keys, keys, nullptr, nullptr, nullptr,
              nullptr, nullptr, log_sum_exp, query, &workspace_bytes));
        } catch (...) {
          cnnlDestroyFlashAttentionDescriptor(descriptor);
          throw;
        }
      }

      VendorFlashPlan(const VendorFlashPlan&) = delete;
      VendorFlashPlan& operator=(const VendorFlashPlan&) = delete;
      ~VendorFlashPlan() { cnnlDestroyFlashAttentionDescriptor(descriptor); }

      Tensor query;
      Tensor keys;
      Tensor log_sum_exp;
      cnnlFlashAttentionDescriptor_t descriptor = nullptr;
      size_t workspace_bytes = 0;
    };

    void vendor_attention(dim_t batch, dim_t heads, dim_t time, dim_t length,
                          const void* q, const void* k, const void* v, void* result) {
      const auto vendor_handle = handle();
      using PlanKey = std::tuple<cnnlHandle_t, dim_t, dim_t, dim_t, dim_t>;
      static thread_local std::map<PlanKey, VendorFlashPlan> plans;
      const auto& plan = plans.try_emplace(PlanKey{vendor_handle, batch, heads, time, length},
                                           vendor_handle, batch, heads, time, length).first->second;
      struct Scratch {
        StorageView workspace{DataType::INT8, Device::MLU};
        StorageView lse{DataType::FLOAT32, Device::MLU};
      };
      static thread_local std::map<cnnlHandle_t, Scratch> workspaces;
      auto& scratch = workspaces[vendor_handle];
      scratch.workspace.resize({static_cast<dim_t>(plan.workspace_bytes)});
      scratch.lse.resize({heads, batch * time});
      CNNL_CHECK(cnnlFlashAttentionForward_v2(
          vendor_handle, plan.descriptor, plan.query, q, plan.keys, k, plan.keys, v,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, nullptr, scratch.workspace.buffer(), plan.workspace_bytes,
          nullptr, nullptr, plan.log_sum_exp, scratch.lse.buffer(), plan.query, result));
    }

    constexpr dim_t cached_max_batch = 64;
    constexpr dim_t cached_max_context = 1500;

    struct CachedKVPlan {
      CachedKVPlan(cnnlHandle_t handle, dim_t batch, dim_t heads, dim_t length)
        : q_desc(CNNL_DTYPE_HALF, {batch, 1, heads, 64})
        , kv_desc(CNNL_DTYPE_HALF, {batch, heads, length, 64})
        , context_desc(CNNL_DTYPE_INT32, {batch})
        , blocks_desc(CNNL_DTYPE_INT32, {batch, 1}) {
        CNNL_CHECK(cnnlGetSingleQueryCachedKVAttnWorkspaceSize_v3(
            handle, nullptr, q_desc, q_desc, kv_desc, kv_desc, checked_dim(length), &workspace_bytes));
      }

      Tensor q_desc, kv_desc, context_desc, blocks_desc;
      size_t workspace_bytes = 0;
    };

    std::vector<int32_t> cached_block_indices() {
      std::vector<int32_t> ids(cached_max_batch);
      std::iota(ids.begin(), ids.end(), 0);
      return ids;
    }

    std::vector<int32_t> cached_context_sizes() {
      std::vector<int32_t> values((cached_max_context + 1) * cached_max_batch);
      for (dim_t length = 0; length <= cached_max_context; ++length)
        std::fill_n(values.data() + length * cached_max_batch, cached_max_batch, length);
      return values;
    }

    void vendor_cached_attention(dim_t batch, dim_t heads, dim_t length,
                                 const void* q, const void* k, const void* v, void* result) {
      const auto vendor_handle = handle();
      using PlanKey = std::tuple<cnnlHandle_t, dim_t, dim_t, dim_t>;
      static thread_local std::map<PlanKey, CachedKVPlan> plans;
      const auto& plan = plans.try_emplace(PlanKey{vendor_handle, batch, heads, length},
                                          vendor_handle, batch, heads, length).first->second;
      struct Scratch {
        StorageView workspace{DataType::INT8, Device::MLU};
        const StorageView block_ids{{cached_max_batch}, cached_block_indices(), Device::MLU};
        const StorageView lengths{{cached_max_context + 1, cached_max_batch},
                                  cached_context_sizes(), Device::MLU};
      };
      static thread_local std::map<cnnlHandle_t, Scratch> workspaces;
      auto& scratch = workspaces[vendor_handle];
      scratch.workspace.resize({static_cast<dim_t>(plan.workspace_bytes)});
      CNNL_CHECK(cnnlSingleQueryCachedKVAttn_v8(
          vendor_handle, nullptr, plan.q_desc, q, plan.kv_desc, k, plan.kv_desc, v,
          nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
          nullptr, nullptr, plan.context_desc, scratch.lengths.data<int32_t>() + length * cached_max_batch,
          plan.blocks_desc, scratch.block_ids.buffer(), nullptr, nullptr, nullptr, nullptr,
          CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE, CNNL_QUANTIZE_NONE,
          1, checked_dim(length), -1, -1, 64, 64, 0.125f, false, CNNL_DTYPE_FLOAT, CNNL_ATTN_MASK_CAUSAL,
          scratch.workspace.buffer(), plan.workspace_bytes, plan.q_desc, result,
          nullptr, nullptr, nullptr, nullptr));
    }

  }

  static bool fused_attention(const StorageView& queries,
                       const StorageView& keys,
                       const StorageView& values,
                       const StorageView* lengths,
                       float scale,
                       bool interleaved_queries,
                       StorageView& output) {
    static const bool encoder_enabled = read_bool_from_env("CT2_MLU_COMPARE_CNNL_ENCODER_FA");
    static const bool decoder_enabled = read_bool_from_env("CT2_MLU_COMPARE_CNNL_DECODER_FA");
    static const bool cached_v8 = read_bool_from_env("CT2_MLU_COMPARE_CNNL_CACHED_KV");
    static const bool cached_cross_only = read_bool_from_env("CT2_MLU_COMPARE_CNNL_CACHED_CROSS_ONLY");

    if ((!encoder_enabled && !decoder_enabled) || lengths || interleaved_queries
        || queries.rank() != 4 || keys.rank() != 4 || keys.shape() != values.shape()
        || queries.dtype() != DataType::FLOAT16 || keys.dtype() != queries.dtype()
        || values.dtype() != queries.dtype() || output.dtype() != queries.dtype()
        || scale != 0.125f || keys.device() != Device::MLU || values.device() != Device::MLU
        || output.device() != Device::MLU || keys.device_index() != queries.device_index()
        || values.device_index() != queries.device_index() || output.device_index() != queries.device_index()
        || queries.empty() || keys.empty() || &output == &queries || &output == &keys || &output == &values
        || output.buffer() == queries.buffer() || output.buffer() == keys.buffer()
        || output.buffer() == values.buffer() || keys.dim(0) != queries.dim(0)
        || keys.dim(1) != queries.dim(1) || queries.dim(3) != 64 || keys.dim(3) != 64)
      return false;

    const dim_t time = queries.dim(2);
    const dim_t kv_length = keys.dim(2);
    const bool encoder = encoder_enabled && time == cached_max_context && kv_length == time;
    const bool cross = decoder_enabled && time == 1 && kv_length == cached_max_context;
    // A single query can attend to all of the valid prefix in CT2's linear cache.
    const bool self = decoder_enabled && !cached_cross_only && time == 1 && kv_length <= 512;
    if (!encoder && !cross && !self)
      return false;

    // Above the cached KV limit, generic single-query FA slows down Whisper
    // on MLU590. Keep both decoder paths on ordinary MLU attention for the
    // entire generate call, even after the number of live rows drops.
    if (!encoder && whisper_greedy_batch_size() > cached_max_batch)
      return false;

    output.resize_as(queries);
    const dim_t batch = queries.dim(0);
    const dim_t heads = queries.dim(1);
    if (cached_v8 && !encoder && batch <= cached_max_batch)
      vendor_cached_attention(batch, heads, kv_length, queries.buffer(),
                              keys.buffer(), values.buffer(), output.buffer());
    else
      vendor_attention(batch, heads, time, kv_length, queries.buffer(),
                       keys.buffer(), values.buffer(), output.buffer());

    auto& calls = encoder ? encoder_calls : (cross ? cross_calls : self_calls);
    calls.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  extern "C" uint64_t ct2_mlu_compare_cnnl_fa_launches(int query_length) {
    if (query_length == -1)
      return self_calls.load(std::memory_order_relaxed);
    if (query_length == 1)
      return cross_calls.load(std::memory_order_relaxed);
    if (query_length == cached_max_context)
      return encoder_calls.load(std::memory_order_relaxed);
    return 0;
  }
}

namespace ctranslate2::ops {
  template<>
  bool FusedAttention::compute<Device::MLU>(const StorageView& queries,
                                           const StorageView& keys,
                                           const StorageView& values,
                                           const StorageView* lengths,
                                           float scale,
                                           bool interleaved_queries,
                                           StorageView& output) const {
    return mlu::fused_attention(queries, keys, values, lengths, scale, interleaved_queries, output);
  }
}
