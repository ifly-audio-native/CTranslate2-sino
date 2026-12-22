#include "whisper_fast_path.h"

#include "cuda/utils.h"

#include <cstdlib>
#include <cstring>

namespace ctranslate2::musa {
  namespace {
    thread_local bool encoder_softmax = false;
    thread_local bool projections = false;

    bool configured_exact_softmax() {
      static const bool enabled = [] {
        const char* value = std::getenv("CT2_MUSA_WHISPER_FAST_PATH");
        return !value || std::strcmp(value, "off") != 0;
      }();
      return enabled;
    }
  }

  WhisperFastPathScope::WhisperFastPathScope(int device, int num_heads)
    : _previous(encoder_softmax) {
    encoder_softmax = false;
    // Small encoders with fewer heads use the existing softmax path.
    if (!configured_exact_softmax() || num_heads < 8)
      return;
    const auto& properties = cuda::get_device_properties(device);
    encoder_softmax = properties.major == 3 && properties.minor == 1;
  }

  WhisperFastPathScope::~WhisperFastPathScope() {
    encoder_softmax = _previous;
  }

  WhisperProjectionScope::WhisperProjectionScope(bool enabled)
    : _previous(projections) {
    projections = enabled;
  }

  WhisperProjectionScope::~WhisperProjectionScope() {
    projections = _previous;
  }

  bool whisper_projections_enabled() {
    return projections;
  }

  bool whisper_exact_softmax_enabled() {
    return encoder_softmax;
  }

  bool trace_whisper_fast_path() {
    static const bool enabled = std::getenv("CT2_MUSA_WHISPER_FAST_PATH_TRACE") != nullptr;
    return enabled;
  }
}
