#include "ctranslate2/ops/flash_attention.h"

#include <array>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>

#include "cuda/utils.h"
#include "dispatch.h"
#include "env.h"

namespace ctranslate2 {
  namespace ops {
    namespace {
      namespace ffi = tvm::ffi;

      std::string mate_asset(const char* name) {
        auto path = read_string_from_env(name, "");
        if (path.empty())
          throw std::runtime_error(std::string("MATE FlashAttention requires ") + name);
        return path;
      }

      class MateStreamScope {
      public:
        explicit MateStreamScope(int device) : _device(device) {
          if (TVMFFIEnvSetStream(kDLExtDev, device, cuda::get_cuda_stream(), &_previous) != 0)
            throw std::runtime_error("Could not set the MATE FlashAttention stream");
        }

        ~MateStreamScope() {
          TVMFFIEnvSetStream(kDLExtDev, _device, _previous, nullptr);
        }

      private:
        const int _device;
        TVMFFIStreamHandle _previous = nullptr;
      };

      ffi::TensorView mate_view(StorageView& storage, std::array<dim_t, 4>& strides) {
        for (dim_t axis = 0; axis < storage.rank(); ++axis)
          strides[axis] = storage.stride(axis);
        // The MATE TME descriptor needs the full byte stride even for batch=1.
        const DLTensor tensor{
          storage.buffer(), {kDLExtDev, storage.device_index()},
          static_cast<int32_t>(storage.rank()),
          {kDLFloat, static_cast<uint8_t>(8 * storage.item_size()), 1},
          const_cast<dim_t*>(storage.shape().data()), strides.data(), 0,
        };
        return ffi::TensorView(&tensor);
      }

      struct MateLauncher {
        explicit MateLauncher(int device_index)
          : device(device_index)
          , object_path(mate_asset("CT2_MUSA_MATE_KERNEL"))
          , module(ffi::Module::LoadFromFile(mate_asset("CT2_MUSA_MATE_LAUNCHER")))
          , run(module->GetFunction("run_htce_flash_atten_512_256x128x128_persistence").value())
        {}

        const int device;
        const std::string object_path;
        const ffi::Module module;
        const ffi::Function run;
      };
    }

    template<>
    void FlashAttention::compute<Device::CUDA>(StorageView& queries,
                                               StorageView& keys,
                                               StorageView& values,
                                               StorageView& output,
                                               StorageView* cached_keys,
                                               StorageView* cached_values,
                                               StorageView* attention,
                                               bool,
                                               StorageView* rotary_cos,
                                               StorageView* rotary_sin,
                                               bool,
                                               StorageView* alibi,
                                               dim_t offset) const {
      TENSOR_CHECK((queries.rank() == 4 && queries.shape() == keys.shape()
                    && queries.shape() == values.shape() && queries.dim(3) == 64
                    && queries.dtype() == DataType::FLOAT16 && keys.dtype() == queries.dtype()
                    && values.dtype() == queries.dtype()),
                   "MATE requires matching FP16 Q/K/V with 64 elements per head");
      TENSOR_CHECK((offset == 0 && !_is_causal && _sliding_window == 0 && !cached_keys
                    && !cached_values && !attention && !rotary_cos && !rotary_sin && !alibi),
                   "MATE supports bidirectional Whisper encoder self-attention");

      const int device = queries.device_index();
      static const MateLauncher launcher(device);
      // The vendor launcher caches a driver module loaded on the first device.
      if (device != launcher.device)
        throw std::runtime_error("MATE FlashAttention supports one MUSA device per process");

      StorageView lse({queries.dim(0), queries.dim(2), queries.dim(1)},
                      DataType::FLOAT32, queries.device());
      output.resize(queries.shape());
      std::array<dim_t, 4> q_strides, k_strides, v_strides, out_strides, lse_strides;
      const MateStreamScope stream(device);
      launcher.run(launcher.object_path, mate_view(queries, q_strides), mate_view(keys, k_strides),
                   mate_view(values, v_strides), static_cast<double>(_queries_scale),
                   mate_view(output, out_strides), mate_view(lse, lse_strides),
                   nullptr, nullptr, nullptr, nullptr, nullptr);
    }
  }
}
