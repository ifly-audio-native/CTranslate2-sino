#include "ctranslate2/ops/ops.h"

namespace ctranslate2 {
  namespace ops {

    // Optional upstream fused paths have generic implementations that remain on MLU.
    template<>
    bool Gemm::try_compute_with_epilogue<Device::MLU>(const StorageView&,
                                                        const StorageView&,
                                                        StorageView&,
                                                        const StorageView*,
                                                        const StorageView*,
                                                        const StorageView*) const {
      return false;
    }

    template<>
    bool Gemm::try_weight_only_int8<Device::MLU>(const StorageView&,
                                                   const StorageView&,
                                                   const StorageView&,
                                                   StorageView&,
                                                   const ActivationType*,
                                                   const StorageView*,
                                                   const StorageView*) const {
      return false;
    }

#ifndef CT2_MLU_FUSED_ATTENTION
    template<>
    bool FusedAttention::compute<Device::MLU>(const StorageView&,
                                                const StorageView&,
                                                const StorageView&,
                                                const StorageView*,
                                                float,
                                                bool,
                                                StorageView&) const {
      return false;
    }
#endif

    template<>
    bool FusedAttention::supports_interleaved_queries<Device::MLU>(DataType) const {
      return false;
    }

    template<>
    bool BeamSearchTopK::compute<Device::MLU>(const StorageView&,
                                                const StorageView&,
                                                dim_t,
                                                dim_t,
                                                StorageView&,
                                                StorageView&) const {
      return false;
    }

    template<>
    bool LayerNorm::supports_fused_bias_residual<Device::MLU>(DataType) const {
      return false;
    }

    template<>
    bool LayerNorm::try_fused_bias_residual<Device::MLU>(const StorageView&,
                                                           const StorageView&,
                                                           const StorageView&,
                                                           const StorageView&,
                                                           const StorageView&,
                                                           StorageView&) const {
      return false;
    }

    // These operators are used by model families outside the MLU Whisper port.
    template<>
    void DequantizeFP8::compute<Device::MLU>(const StorageView&,
                                             const StorageView&,
                                             StorageView&) const {
      throw std::invalid_argument("DequantizeFP8 is not supported on MLU");
    }

    template<>
    void GatedDeltaNet::compute<Device::MLU, float>(const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    const StorageView&,
                                                    StorageView&,
                                                    StorageView&) const {
      throw std::invalid_argument("GatedDeltaNet is not supported on MLU");
    }

    template<>
    void ConvTranspose1D::compute<Device::MLU, float>(const StorageView&,
                                                      const StorageView&,
                                                      const StorageView*,
                                                      StorageView&) const {
      throw std::invalid_argument("ConvTranspose1D is not supported on MLU");
    }

    template<>
    void CausalDepthwiseConv1D::compute<Device::MLU, float>(const StorageView&,
                                                            const StorageView&,
                                                            const StorageView*,
                                                            StorageView&,
                                                            StorageView&) const {
      throw std::invalid_argument("CausalDepthwiseConv1D is not supported on MLU");
    }

    template<>
    void Snake::compute<Device::MLU, float>(const StorageView&,
                                            const StorageView&,
                                            StorageView&) const {
      throw std::invalid_argument("Snake is not supported on MLU");
    }

    template<>
    void MoeTopK::compute<Device::MLU, float>(const StorageView&,
                                              StorageView&,
                                              StorageView&) const {
      throw std::invalid_argument("MoeTopK is not supported on MLU");
    }

  }
}
