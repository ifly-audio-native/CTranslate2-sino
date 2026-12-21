#include "runtime.h"

#include "ctranslate2/allocator.h"
#include <acl/error_codes/rt_error_codes.h>
#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ctranslate2 { namespace ascend {
  void check(int status, const char* operation) {
    if (status != ACL_SUCCESS) {
      const char* detail = aclGetRecentErrMsg();
      throw std::runtime_error(std::string(operation) + " failed (" + std::to_string(status)
                               + ")" + (detail ? ": " + std::string(detail) : ""));
    }
  }

  // Contexts are shared by workers on the same device so model buffers can be
  // shared. Each worker owns its stream and workspace within that context.
  struct Runtime {
    std::mutex mutex;
    std::map<int, aclrtContext> contexts;
    bool owns_initialization = false;
    Runtime() {
      const int status = aclInit(nullptr);
      if (status != ACL_ERROR_REPEAT_INITIALIZE)
        check(status, "aclInit");
      owns_initialization = status == ACL_SUCCESS;
    }
    ~Runtime() {
      for (const auto& item : contexts)
        aclrtDestroyContext(item.second);
      if (owns_initialization) aclFinalize();
    }
    aclrtContext context(int index) {
      std::lock_guard<std::mutex> lock(mutex);
      auto found = contexts.find(index);
      if (found != contexts.end()) return found->second;
      aclrtContext value = nullptr;
      ASCEND_CHECK(aclrtCreateContext(&value, index));
      contexts.emplace(index, value);
      return value;
    }
  };

  static Runtime& runtime() {
    static Runtime instance;
    return instance;
  }

  static void bind_context(aclrtContext context) {
    // Query the runtime's thread-local context so interleaving with another ACL
    // user cannot invalidate a CT2-only cache. Only bind when it actually differs.
    aclrtContext current = nullptr;
    const int status = aclrtGetCurrentContext(&current);
    if (status != ACL_ERROR_RT_CONTEXT_NULL)
      check(status, "aclrtGetCurrentContext");
    if (current != context)
      ASCEND_CHECK(aclrtSetCurrentContext(context));
  }

  struct WorkerStream {
    const uint64_t id;
    aclrtContext context;
    aclrtStream stream = nullptr;
    void* scratch = nullptr;
    size_t scratch_size = 0;
    std::mutex cache_mutex;
    std::multimap<size_t, void*> cached_blocks;
    size_t cached_bytes = 0;
    static uint64_t next_id() {
      static std::atomic<uint64_t> counter{0};
      return ++counter;
    }
    explicit WorkerStream(int index) : id(next_id()), context(runtime().context(index)) {
      bind_context(context);
      ASCEND_CHECK(aclrtCreateStream(&stream));
    }
    ~WorkerStream() {
      aclrtSetCurrentContext(context);
      aclrtSynchronizeStream(stream);
      for (const auto& block : cached_blocks) aclrtFree(block.second);
      if (scratch) aclrtFree(scratch);
      aclrtDestroyStream(stream);
    }
  };
  static thread_local int selected_device = 0;
  static thread_local std::map<int, std::shared_ptr<WorkerStream>> worker_streams;

  static WorkerStream& worker() {
    auto& value = worker_streams[selected_device];
    if (!value) value = std::make_shared<WorkerStream>(selected_device);
    bind_context(value->context);
    return *value;
  }

  int device_count() {
    runtime();
    uint32_t count = 0;
    ASCEND_CHECK(aclrtGetDeviceCount(&count));
    return static_cast<int>(count);
  }
  int current_device() { return selected_device; }
  void set_device(int index) {
    if (index < 0 || index >= device_count())
      throw std::invalid_argument("Invalid Ascend device index: " + std::to_string(index));
    // Create/bind first; leave the selected index unchanged on failure.
    auto ctx = runtime().context(index);
    bind_context(ctx);
    selected_device = index;
  }
  aclrtStream stream() { return worker().stream; }
  void synchronize() { ASCEND_CHECK(aclrtSynchronizeStream(stream())); }
  void* workspace(size_t bytes) {
    auto& state = worker();
    if (bytes > state.scratch_size) {
      // Resizing is rare; keep old storage alive until its stream has completed.
      synchronize();
      void* next = nullptr;
      ASCEND_CHECK(aclrtMalloc(&next, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
      if (state.scratch) aclrtFree(state.scratch);
      state.scratch = next;
      state.scratch_size = bytes;
    }
    return state.scratch;
  }
  void copy_bytes(const void* from, void* to, size_t bytes, aclrtMemcpyKind kind) {
    if (!bytes || from == to) return;
    if (kind == ACL_MEMCPY_DEVICE_TO_DEVICE)
      ASCEND_CHECK(aclrtMemcpyAsync(to, bytes, from, bytes, kind, stream()));
    else {
      // CT2 callers may immediately reuse/page out the pageable host buffer.
      synchronize();
      ASCEND_CHECK(aclrtMemcpy(to, bytes, from, bytes, kind));
    }
  }

  class AscendAllocator : public Allocator {
    struct Allocation {
      size_t bytes;
      uint64_t stream_id;
    };
    // Keep the allocator stable when a StorageView crosses a worker boundary.
    // Only free blocks are cached, privately to their originating stream.
    std::mutex _mutex;
    std::unordered_map<void*, Allocation> _allocations;
    std::map<uint64_t, std::weak_ptr<WorkerStream>> _streams;
    static constexpr size_t max_cached_bytes = size_t(512) << 20;

    static size_t allocation_capacity(size_t bytes) {
      if (bytes > max_cached_bytes) return bytes;
      // Eight size classes per power-of-two interval let growing decoder
      // buffers reuse blocks. Rounding only to 512B leaves a new cached block
      // at nearly every KV length and quickly fills the bounded free list.
      // Above 4KiB the extra capacity is at most 12.5% of the requested bytes.
      size_t alignment = 512;
      while (alignment * 16 < bytes) alignment *= 2;
      return (bytes + alignment - 1) / alignment * alignment;
    }

  public:
    void* allocate(size_t bytes, int index) override {
      if (!bytes) return nullptr;
      const ScopedDeviceSetter scope(Device::ASCEND, index < 0 ? current_device() : index);
      auto& state = worker();
      void* ptr = nullptr;
      size_t capacity = allocation_capacity(bytes);
      {
        std::lock_guard<std::mutex> lock(state.cache_mutex);
        auto block = state.cached_blocks.lower_bound(capacity);
        // Avoid consuming a large attention buffer for a tiny decoder tensor.
        if (block != state.cached_blocks.end() && block->first / 2 <= capacity) {
          capacity = block->first;
          ptr = block->second;
          state.cached_bytes -= capacity;
          state.cached_blocks.erase(block);
        }
      }
      if (!ptr) ASCEND_CHECK(aclrtMalloc(&ptr, capacity, ACL_MEM_MALLOC_HUGE_FIRST));
      {
        std::lock_guard<std::mutex> lock(_mutex);
        _allocations.emplace(ptr, Allocation{capacity, state.id});
        _streams[state.id] = worker_streams.at(current_device());
      }
      return ptr;
    }
    void free(void* ptr, int index) override {
      if (!ptr) return;
      const ScopedDeviceSetter scope(Device::ASCEND, index < 0 ? current_device() : index);
      auto& state = worker();
      Allocation allocation{0, 0};
      {
        std::lock_guard<std::mutex> lock(_mutex);
        auto found = _allocations.find(ptr);
        if (found != _allocations.end()) {
          allocation = found->second;
          _allocations.erase(found);
        }
      }
      if (allocation.stream_id == state.id) {
        std::lock_guard<std::mutex> lock(state.cache_mutex);
        if (allocation.bytes <= max_cached_bytes - state.cached_bytes) {
          // Commands on this stream are ordered. Reuse never crosses streams,
          // so its previous reads/writes finish before the next use starts.
          state.cached_blocks.emplace(allocation.bytes, ptr);
          state.cached_bytes += allocation.bytes;
          return;
        }
        ASCEND_CHECK(aclrtSynchronizeStream(state.stream));
      } else {
        // A transferred StorageView can be released by another worker or the
        // model loader. Keep this uncommon path conservative, without events.
        ASCEND_CHECK(aclrtSynchronizeDevice());
      }
      ASCEND_CHECK(aclrtFree(ptr));
    }
    void clear_cache() override {
      std::vector<std::shared_ptr<WorkerStream>> streams;
      {
        std::lock_guard<std::mutex> lock(_mutex);
        for (auto it = _streams.begin(); it != _streams.end();) {
          if (auto state = it->second.lock()) {
            streams.emplace_back(std::move(state));
            ++it;
          } else {
            it = _streams.erase(it);
          }
        }
      }
      aclrtContext previous = nullptr;
      const int status = aclrtGetCurrentContext(&previous);
      if (status != ACL_ERROR_RT_CONTEXT_NULL) check(status, "aclrtGetCurrentContext");
      for (const auto& state : streams) {
        bind_context(state->context);
        std::lock_guard<std::mutex> lock(state->cache_mutex);
        ASCEND_CHECK(aclrtSynchronizeStream(state->stream));
        for (const auto& block : state->cached_blocks) ASCEND_CHECK(aclrtFree(block.second));
        state->cached_blocks.clear();
        state->cached_bytes = 0;
      }
      // A worker may have exited after the snapshot. Destroy the last stream
      // references before restoring the caller's context.
      streams.clear();
      if (previous) bind_context(previous);
    }
  };
} // namespace ascend

  template<> Allocator& get_allocator<Device::ASCEND>() {
    static ascend::AscendAllocator allocator;
    return allocator;
  }
} // namespace ctranslate2
