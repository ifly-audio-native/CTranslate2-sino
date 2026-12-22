#include "mlu/runtime.h"
#include "ctranslate2/random.h"
#include "env.h"
#include "utils.h"

#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>

namespace ctranslate2 {
  namespace mlu {
    static thread_local bool in_whisper_batch = false;
    static thread_local size_t greedy_batch_size = 0;

    WhisperBatchScope::WhisperBatchScope(bool active, size_t batch_size)
      : _previous(in_whisper_batch)
      , _previous_greedy_batch_size(greedy_batch_size) {
      in_whisper_batch = active;
      greedy_batch_size = batch_size;
    }

    WhisperBatchScope::~WhisperBatchScope() {
      in_whisper_batch = _previous;
      greedy_batch_size = _previous_greedy_batch_size;
    }

    bool whisper_batch_active() {
      return in_whisper_batch;
    }

    size_t whisper_greedy_batch_size() {
      return greedy_batch_size;
    }

    struct Context {
      int device;
      uint64_t seed = get_random_seed();
      uint64_t offset = 0;
      cnrtQueue_t queue = nullptr;
      cnnlHandle_t handle = nullptr;
      explicit Context(int index) : device(index) {
        MLU_CHECK(cnrtQueueCreate(&queue));
        try {
          CNNL_CHECK(cnnlCreate(&handle));
          CNNL_CHECK(cnnlSetQueue(handle, queue));
        } catch (...) {
          if (handle)
            cnnlDestroy(handle);
          cnrtQueueDestroy(queue);
          throw;
        }
      }
      ~Context() {
        int previous = 0;
        cnrtGetDevice(&previous);
        cnrtSetDevice(device);
        cnrtQueueSync(queue);
        cnnlDestroy(handle);
        cnrtQueueDestroy(queue);
        cnrtSetDevice(previous);
      }
    };
    static std::shared_ptr<Context> shared_context() {
      int index;
      MLU_CHECK(cnrtGetDevice(&index));
      static thread_local std::map<int, std::shared_ptr<Context>> contexts;
      auto &entry = contexts[index];
      if (!entry)
        entry = std::make_shared<Context>(index);
      return entry;
    }
    static Context &context() { return *shared_context(); }
    std::pair<uint64_t, uint64_t> next_random_sequence(size_t count) {
      auto &state = context();
      const auto result = std::make_pair(state.seed, state.offset);
      state.offset += std::max<size_t>(4, (count + 3) / 4 * 4);
      return result;
    }
    cnrtQueue_t queue() { return context().queue; }
    cnnlHandle_t handle() { return context().handle; }

    // Reuse is confined to the queue on which the buffer was released. FIFO
    // ordering prevents overwriting pending reads; foreign queues get a separate
    // cache. clear_cache synchronizes before physically freeing cached memory.
    class CachingAllocator : public Allocator {
      using Key = std::tuple<int, uintptr_t, size_t>;
      struct Allocation {
        int device;
        size_t bytes;
        std::shared_ptr<Context> owner;
      };
      std::mutex _mutex;
      std::map<Key, std::vector<void *>> _free;
      std::unordered_map<void *, Allocation> _live;
      std::map<int, size_t> _cached_bytes;
      size_t _cache_limit;

      // Called with the allocator lock held and the target device selected.
      void release_cached(int device, size_t target) {
        if (_cached_bytes[device] <= target)
          return;
        MLU_CHECK(cnrtSyncDevice());
        auto it = _free.lower_bound(Key(device, 0, 0));
        while (it != _free.end() && std::get<0>(it->first) == device &&
               _cached_bytes[device] > target) {
          MLU_CHECK(cnrtFree(it->second.back()));
          _cached_bytes[device] -= std::get<2>(it->first);
          it->second.pop_back();
          if (it->second.empty())
            it = _free.erase(it);
        }
      }

    public:
      CachingAllocator() {
        const int limit_mb = read_int_from_env("CT2_MLU_CACHE_LIMIT_MB", 1024);
        if (limit_mb < 0)
          throw std::invalid_argument("CT2_MLU_CACHE_LIMIT_MB must be nonnegative");
        _cache_limit = size_t(limit_mb) << 20;
      }
      void *allocate(size_t bytes, int index) override {
        if (!bytes)
          return nullptr;
        if (index < 0)
          MLU_CHECK(cnrtGetDevice(&index));
        ScopedDeviceSetter scoped(Device::MLU, index);
        auto owner = shared_context();
        const auto stream = reinterpret_cast<uintptr_t>(owner->queue);
        // Geometric bins allow growing decoder KV buffers to reuse memory.
        // Fine 512-byte bins retain one obsolete allocation per token/shape.
        size_t rounded = 512;
        while (rounded < bytes) {
          if (rounded > std::numeric_limits<size_t>::max() / 2)
            throw std::bad_alloc();
          rounded *= 2;
        }
        // A [128, 12, 1500, 64] half cross-KV tensor uses 281.25 MiB.
        // Avoid rounding large blocks all the way up to the next power of
        // two. Keep existing bins for small, frequently changing allocations.
        const bool large = bytes >= (size_t(16) << 20) && whisper_batch_active();
        if (large) {
          const size_t step = rounded / 32;
          rounded = ((bytes - 1) / step + 1) * step;
        }
        const size_t max_block = large ? rounded + rounded / 8
          : rounded > std::numeric_limits<size_t>::max() / 2
            ? std::numeric_limits<size_t>::max() : rounded * 2;
        std::lock_guard<std::mutex> lock(_mutex);
        auto it = _free.lower_bound(Key(index, stream, rounded));
        void *ptr = nullptr;
        size_t allocated = rounded;
        if (it != _free.end() && std::get<0>(it->first) == index &&
            std::get<1>(it->first) == stream && std::get<2>(it->first) <= max_block) {
          allocated = std::get<2>(it->first);
          _cached_bytes[index] -= allocated;
          ptr = it->second.back();
          it->second.pop_back();
          if (it->second.empty())
            _free.erase(it);
        } else {
          if (cnrtMalloc(&ptr, allocated) != cnrtSuccess) {
            release_cached(index, 0);
            MLU_CHECK(cnrtMalloc(&ptr, allocated));
          }
        }
        _live.emplace(ptr, Allocation{index, allocated, std::move(owner)});
        return ptr;
      }
      void free(void *ptr, int) override {
        if (!ptr)
          return;
        std::lock_guard<std::mutex> lock(_mutex);
        const auto it = _live.find(ptr);
        if (it == _live.end())
          throw std::runtime_error("MLU allocator: unknown pointer");
        ScopedDeviceSetter scoped(Device::MLU, it->second.device);
        const auto release_queue = queue();
        // A StorageView may be destroyed by a different worker. Keep its
        // allocation queue alive and finish pending work before transferring
        // the buffer into that worker's reuse cache.
        if (it->second.owner->queue != release_queue)
          MLU_CHECK(cnrtQueueSync(it->second.owner->queue));
        const int device = it->second.device;
        const size_t bytes = it->second.bytes;
        if (bytes > _cache_limit) {
          MLU_CHECK(cnrtQueueSync(release_queue));
          MLU_CHECK(cnrtFree(ptr));
        } else {
          if (_cached_bytes[device] > _cache_limit - bytes)
            release_cached(device, (_cache_limit - bytes) / 2);
          _free[Key(device, reinterpret_cast<uintptr_t>(release_queue), bytes)].push_back(ptr);
          _cached_bytes[device] += bytes;
        }
        _live.erase(it);
      }
      void clear_cache() override {
        std::lock_guard<std::mutex> lock(_mutex);
        int previous = 0;
        MLU_CHECK(cnrtGetDevice(&previous));
        for (const auto &entry : _cached_bytes) {
          MLU_CHECK(cnrtSetDevice(entry.first));
          release_cached(entry.first, 0);
        }
        _free.clear();
        MLU_CHECK(cnrtSetDevice(previous));
      }
    };
  } // namespace mlu

  template <> Allocator &get_allocator<Device::MLU>() {
    static mlu::CachingAllocator allocator;
    return allocator;
  }

  namespace mlu {
    int device_count() {
      unsigned int count = 0;
      return cnrtGetDeviceCount(&count) == cnrtSuccess ? int(count) : 0;
    }
    int current_device() {
      int index;
      MLU_CHECK(cnrtGetDevice(&index));
      return index;
    }
    void set_device(int index) { MLU_CHECK(cnrtSetDevice(index)); }
    void synchronize_device() { MLU_CHECK(cnrtSyncDevice()); }
    void synchronize() { MLU_CHECK(cnrtQueueSync(queue())); }
    bool supports_float16(int index) {
      cnrtDeviceProp_t props;
      MLU_CHECK(cnrtGetDeviceProperties(&props, index));
      return props.FP16ComputingSupported;
    }
    std::string device_name(int index) {
      cnrtDeviceProp_t props;
      MLU_CHECK(cnrtGetDeviceProperties(&props, index));
      return props.name;
    }
    void copy_bytes(const void* src, void* dst, size_t bytes,
                    Device src_device, Device dst_device) {
      if (!bytes || (src == dst && src_device == dst_device))
        return;
      if ((src_device != Device::CPU && src_device != Device::MLU)
          || (dst_device != Device::CPU && dst_device != Device::MLU)
          || (src_device == Device::CPU && dst_device == Device::CPU))
        throw std::invalid_argument("MLU copy requires CPU/MLU device pairs");
      if (src_device == Device::MLU && dst_device == Device::MLU) {
        MLU_CHECK(cnrtMemcpyAsync(dst, const_cast<void*>(src), bytes, queue(),
                                 cnrtMemcpyDevToDev));
      } else {
        // Blocking transfers preserve pageable host buffer lifetimes.
        synchronize();
        const auto kind = src_device == Device::CPU ? cnrtMemcpyHostToDev : cnrtMemcpyDevToHost;
        MLU_CHECK(cnrtMemcpy(dst, const_cast<void*>(src), bytes, kind));
      }
    }
  }
}
