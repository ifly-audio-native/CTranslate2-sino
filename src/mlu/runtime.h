#pragma once

#include <cstddef>
#include <string>

#include "ctranslate2/devices.h"

namespace ctranslate2 {
  namespace mlu {
    // Keep allocation/mask tuning independent of the initial greedy decode size.
    // The live batch shrinks as hypotheses finish on this worker.
    class WhisperBatchScope {
    public:
      explicit WhisperBatchScope(bool active, size_t greedy_batch_size = 0);
      ~WhisperBatchScope();
      WhisperBatchScope(const WhisperBatchScope&) = delete;
      WhisperBatchScope& operator=(const WhisperBatchScope&) = delete;
    private:
      bool _previous;
      size_t _previous_greedy_batch_size;
    };

    bool whisper_batch_active();
    size_t whisper_greedy_batch_size();
    int device_count();
    int current_device();
    void set_device(int index);
    void synchronize_device();
    void synchronize();
    bool supports_float16(int index);
    std::string device_name(int index);
    void copy_bytes(const void* src, void* dst, size_t bytes,
                    Device src_device, Device dst_device);
  }
}
