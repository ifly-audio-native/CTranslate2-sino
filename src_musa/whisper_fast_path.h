#pragma once

namespace ctranslate2::musa {

  // Applies only to the current CT2 worker's Whisper encoder invocation.
  class WhisperFastPathScope {
  public:
    WhisperFastPathScope(int device, int num_heads);
    ~WhisperFastPathScope();

    WhisperFastPathScope(const WhisperFastPathScope&) = delete;
    WhisperFastPathScope& operator=(const WhisperFastPathScope&) = delete;

  private:
    bool _previous;
  };

  // Restrict fused output conversion to the active Whisper worker.
  class WhisperProjectionScope {
  public:
    explicit WhisperProjectionScope(bool enabled);
    ~WhisperProjectionScope();
    WhisperProjectionScope(const WhisperProjectionScope&) = delete;
    WhisperProjectionScope& operator=(const WhisperProjectionScope&) = delete;

  private:
    bool _previous;
  };

  bool whisper_projections_enabled();
  bool whisper_exact_softmax_enabled();
  bool trace_whisper_fast_path();

}
