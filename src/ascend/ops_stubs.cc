#include <stdexcept>

#include "ctranslate2/ops/awq/dequantize_awq.h"
#include "ctranslate2/ops/awq/gemm.h"
#include "ctranslate2/ops/awq/gemv.h"
#include "ctranslate2/ops/beam_search_topk.h"
#include "ctranslate2/ops/causal_depthwise_conv1d.h"
#include "ctranslate2/ops/conv_transpose1d.h"
#include "ctranslate2/ops/dequantize_fp8.h"
#include "ctranslate2/ops/gated_delta_net.h"
#include "ctranslate2/ops/gemm.h"
#include "ctranslate2/ops/layer_norm.h"
#include "ctranslate2/ops/moe_topk.h"
#include "ctranslate2/ops/snake.h"

namespace ctranslate2 {
  namespace ops {

    // Decline optional fused paths so CT2 runs its existing operators on Ascend.
    template<>
    bool BeamSearchTopK::compute<Device::ASCEND>(
        const StorageView&, const StorageView&, dim_t, dim_t, StorageView&, StorageView&) const {
      return false;
    }

    template<>
    bool Gemm::try_weight_only_int8<Device::ASCEND>(
        const StorageView&, const StorageView&, const StorageView&, StorageView&,
        const ActivationType*, const StorageView*, const StorageView*) const {
      return false;
    }

    template<>
    bool Gemm::try_compute_with_epilogue<Device::ASCEND>(
        const StorageView&, const StorageView&, StorageView&,
        const StorageView*, const StorageView*, const StorageView*) const {
      return false;
    }

    template<>
    bool LayerNorm::supports_fused_bias_residual<Device::ASCEND>(DataType) const {
      return false;
    }

    template<>
    bool LayerNorm::try_fused_bias_residual<Device::ASCEND>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&,
        const StorageView&, StorageView&) const {
      return false;
    }

    // These operators are outside the Ascend FP16/FP32 Whisper backend.
    // Keep dispatch linkable and fail on the requested device.
    template<>
    void DequantizeAwq::dequantize<Device::ASCEND, int32_t, float16_t>(
        const StorageView&, const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("AWQ dequantization is unsupported on Ascend");
    }

    template<>
    void GemmAwq::compute<Device::ASCEND, float16_t, int32_t>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("AWQ GEMM is unsupported on Ascend");
    }

    template<>
    void GemvAwq::compute_gemv<Device::ASCEND, float16_t, int32_t>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("AWQ GEMV is unsupported on Ascend");
    }

    template<>
    void GemvAwq::compute_gemv2<Device::ASCEND, float16_t, int32_t>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("AWQ GEMV is unsupported on Ascend");
    }

    template<>
    void DequantizeFP8::compute<Device::ASCEND>(
        const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("FP8 dequantization is unsupported on Ascend");
    }

    template<>
    void GatedDeltaNet::compute<Device::ASCEND, float>(
        const StorageView&, const StorageView&, const StorageView&, const StorageView&,
        const StorageView&, StorageView&, StorageView&) const {
      throw std::invalid_argument("GatedDeltaNet is unsupported on Ascend");
    }

    template<>
    void ConvTranspose1D::compute<Device::ASCEND, float>(
        const StorageView&, const StorageView&, const StorageView*, StorageView&) const {
      throw std::invalid_argument("ConvTranspose1D is unsupported on Ascend");
    }

    template<>
    void CausalDepthwiseConv1D::compute<Device::ASCEND, float>(
        const StorageView&, const StorageView&, const StorageView*, StorageView&, StorageView&) const {
      throw std::invalid_argument("CausalDepthwiseConv1D is unsupported on Ascend");
    }

    template<>
    void Snake::compute<Device::ASCEND, float>(
        const StorageView&, const StorageView&, StorageView&) const {
      throw std::invalid_argument("Snake is unsupported on Ascend");
    }

    template<>
    void MoeTopK::compute<Device::ASCEND, float>(
        const StorageView&, StorageView&, StorageView&) const {
      throw std::invalid_argument("MoeTopK is unsupported on Ascend");
    }

  }
}
