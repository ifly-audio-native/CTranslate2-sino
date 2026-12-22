#include "triton_kernels.h"

#include <cn_api.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "runtime.h"
#include "utils.h"

namespace ctranslate2::mlu {
  namespace {
    std::atomic<uint64_t> bias_residual_launches{0};

    void check_driver(CNresult status, const char* operation) {
      if (status != CN_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": CNDRV status " + std::to_string(status));
    }

    class TritonModule {
    public:
      explicit TritonModule(cnrtQueue_t queue)
        : _queue(queue), _device(current_device()) {
        check_driver(cnCtxGetCurrent(&_context), "cnCtxGetCurrent");
        if (!_context)
          throw std::runtime_error("The CT2 queue has no current CNDRV context");
      }

      TritonModule(const TritonModule&) = delete;
      TritonModule& operator=(const TritonModule&) = delete;

      ~TritonModule() {
        if (!_module)
          return;
        int previous_device;
        CNcontext previous_context;
        if (cnrtGetDevice(&previous_device) != cnrtSuccess
            || cnCtxGetCurrent(&previous_context) != CN_SUCCESS)
          return;
        if (cnrtSetDevice(_device) == cnrtSuccess && cnCtxSetCurrent(_context) == CN_SUCCESS) {
          if (cnrtQueueSync(_queue) == cnrtSuccess)
            cnModuleUnload(_module);
        }
        cnrtSetDevice(previous_device);
        cnCtxSetCurrent(previous_context);
      }

      void launch(const std::vector<char>& binary, const char* symbol, unsigned grid,
                  void** arguments) {
        if (!_kernel) {
          check_driver(cnModuleLoadFatBinary(binary.data(), &_module), "cnModuleLoadFatBinary");
          check_driver(cnModuleGetKernel(_module, symbol, &_kernel), "cnModuleGetKernel");
        }
        check_driver(cnInvokeKernel(_kernel, grid, 1, 1, CN_KERNEL_CLASS_BLOCK, 0, _queue,
                                    arguments, nullptr), "cnInvokeKernel");
      }

    private:
      const cnrtQueue_t _queue;
      const int _device;
      CNcontext _context = nullptr;
      CNmodule _module = nullptr;
      CNkernel _kernel = nullptr;
    };
    struct BiasResidual {
      static constexpr auto env = "CT2_MLU_TRITON_BIAS_RESIDUAL_CNBIN";
      static constexpr auto symbol = "bias_residual_inplace";
      static constexpr unsigned grid = 25;  // ceil(5 * 1280 / 256)
    };

    template <typename Spec>
    bool try_launch(void** arguments) {
      static const auto binary = [] {
        const char* path = std::getenv(Spec::env);
        if (!path || !*path)
          return std::vector<char>{};
        std::ifstream file(path, std::ios::binary);
        if (!file || file.peek() == std::ifstream::traits_type::eof())
          throw std::runtime_error(std::string("Cannot read ") + Spec::env);
        return std::vector<char>(std::istreambuf_iterator<char>(file), {});
      }();
      if (binary.empty())
        return false;

      // Initialize the queue before the module cache so it outlives the modules.
      const auto current_queue = queue();
      static thread_local std::map<cnrtQueue_t, TritonModule> modules;
      auto it = modules.find(current_queue);
      if (it == modules.end()) {
        if (device_name(current_device()).find("MLU590") == std::string::npos)
          return false;
        it = modules.try_emplace(current_queue, current_queue).first;
      }
      it->second.launch(binary, Spec::symbol, Spec::grid, arguments);
      return true;
    }

    bool aligned(const void* pointer) {
      return reinterpret_cast<uintptr_t>(pointer) % 16 == 0;
    }

    bool overlaps(const void* first, size_t first_size, const void* second, size_t second_size) {
      const auto a = reinterpret_cast<uintptr_t>(first);
      const auto b = reinterpret_cast<uintptr_t>(second);
      return a <= b ? b - a < first_size : a - b < second_size;
    }
  }

  bool try_triton_bias_residual(void* output, const void* bias, const void* residual) {
    constexpr size_t bias_bytes = 1280 * sizeof(uint16_t);
    constexpr size_t output_bytes = 5 * bias_bytes;
    if (!aligned(output) || !aligned(bias) || !aligned(residual)
        || overlaps(output, output_bytes, bias, bias_bytes)
        || overlaps(output, output_bytes, residual, output_bytes)
        || overlaps(bias, bias_bytes, residual, output_bytes))
      return false;
    void* arguments[] = {&output, &bias, &residual};
    if (!try_launch<BiasResidual>(arguments))
      return false;
    bias_residual_launches.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  extern "C" uint64_t ct2_mlu_triton_bias_residual_launches() {
    return bias_residual_launches.load(std::memory_order_relaxed);
  }
}
