#include "runtime.h"

#include "ctranslate2/allocator.h"
#include <acl/error_codes/rt_error_codes.h>
#include <atomic>
#include "env.h"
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

  bool whisper_batch_enabled() {
    static const bool enabled = read_bool_from_env("CT2_WHISPER_BATCH_OPT", true)
      && read_string_from_env("CT2_ASCEND_FUSED_ATTENTION") == "all";
    return enabled;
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
    size_t cached_large = 0;
    bool in_encoder = false;
    size_t encoder_limit = 0;
    size_t decoder_limit = 0;
    size_t decoder_small_limit = size_t(512) << 20;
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
  void* workspace(size_t bytes, aclrtStream bound_stream) {
    // ACLNN_RUN acquired this worker immediately before the ACLNN query.
    // Do not re-query the context for a second time on a workspace hit.
    auto& slot = worker_streams[selected_device];
    if (whisper_batch_enabled() && slot && slot->stream == bound_stream
        && bytes <= slot->scratch_size)
      return slot->scratch;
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

    static constexpr size_t large_min = size_t(32) << 20;
    static constexpr size_t small_budget = size_t(384) << 20;
    static size_t allocation_capacity(size_t bytes) {
      if (whisper_batch_enabled() && bytes >= large_min) return bytes;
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
    static void end_encoder() {
      auto& state = worker();
      state.in_encoder = false;
      std::lock_guard<std::mutex> lock(state.cache_mutex);
      auto it = state.cached_blocks.lower_bound(large_min);
      if (it == state.cached_blocks.end() && state.scratch_size <= (size_t(256)<<20))
        return;
      ASCEND_CHECK(aclrtSynchronizeStream(state.stream));
      while (it != state.cached_blocks.end()) {
        ASCEND_CHECK(aclrtFree(it->second));
        state.cached_large -= it->first;
        state.cached_bytes -= it->first;
        it = state.cached_blocks.erase(it);
      }
      if (state.scratch_size > (size_t(256) << 20)) {
        ASCEND_CHECK(aclrtFree(state.scratch));
        state.scratch = nullptr;
        state.scratch_size = 0;
      }
    }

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
        if (block != state.cached_blocks.end()
            && (!whisper_batch_enabled() ? block->first / 2 <= capacity
                : capacity >= large_min
                ? block->first - capacity <= capacity / 8
                : (block->first < large_min && block->first / 2 <= capacity))) {
          capacity = block->first;
          ptr = block->second;
          state.cached_bytes -= capacity;
          if (capacity >= large_min) state.cached_large -= capacity;
          state.cached_blocks.erase(block);
        }
      }
      if (!ptr) {
        auto status = aclrtMalloc(&ptr, capacity, ACL_MEM_MALLOC_HUGE_FIRST);
        if (status != ACL_SUCCESS && whisper_batch_enabled()) {
          std::lock_guard<std::mutex> lock(state.cache_mutex);
          if (!state.cached_blocks.empty()) {
            ASCEND_CHECK(aclrtSynchronizeStream(state.stream));
            while (!state.cached_blocks.empty()) {
              const auto it = state.cached_blocks.begin();
              ASCEND_CHECK(aclrtFree(it->second));
              state.cached_bytes -= it->first;
              if (it->first >= large_min) state.cached_large -= it->first;
              state.cached_blocks.erase(it);
            }
            ptr = nullptr;
            status = aclrtMalloc(&ptr, capacity, ACL_MEM_MALLOC_HUGE_FIRST);
          }
        }
        check(status, "aclrtMalloc");
      }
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
        const bool large = allocation.bytes >= large_min;
        const size_t limit = state.in_encoder ? state.encoder_limit : state.decoder_limit;
        const size_t small_limit = state.in_encoder ? small_budget : state.decoder_small_limit;
        const size_t budget = !whisper_batch_enabled() ? max_cached_bytes
          : large ? limit : small_limit;
        const size_t held = !whisper_batch_enabled() ? state.cached_bytes
          : large ? state.cached_large : state.cached_bytes - state.cached_large;
        const size_t remaining = held < budget ? budget - held : 0;
        if (allocation.bytes <= remaining) {
          // Commands on this stream are ordered. Reuse never crosses streams,
          // so its previous reads/writes finish before the next use starts.
          state.cached_blocks.emplace(allocation.bytes, ptr);
          if (large) state.cached_large += allocation.bytes;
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
        state->cached_large = 0;
      }
      // A worker may have exited after the snapshot. Destroy the last stream
      // references before restoring the caller's context.
      streams.clear();
      if (previous) bind_context(previous);
    }
  };
  void encoder_phase(bool enabled, size_t width) {
    if (!enabled) {
      AscendAllocator::end_encoder();
      return;
    }
    auto& w = worker();
    // Free storage only. Tensor and workspace allocations are separate.
    w.in_encoder = true;
    w.encoder_limit = size_t(width <= 384 ? 896 : width <= 768 ? 4096 : 8192) << 20;
    w.decoder_limit = size_t(width <= 384 ? 144 : width <= 768 ? 576 : 992) << 20;
    w.decoder_small_limit = size_t(width <= 384 ? 96 : width <= 768 ? 384 : 1216) << 20;
  }
} // namespace ascend

  template<> Allocator& get_allocator<Device::ASCEND>() {
    static ascend::AscendAllocator allocator;
    return allocator;
  }
} // namespace ctranslate2
