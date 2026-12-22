#pragma once
#include "ctranslate2/devices.h"
#include "env.h"

#if defined(CT2_WITH_ASCEND) || defined(CT2_WITH_MLU) || defined(CT2_WITH_MUSA) || defined(CT2_WITH_PPU)
#  define CT2_WHISPER_ACCELERATOR
#endif

namespace ctranslate2 {
  namespace whisper_batch {
#ifdef CT2_WHISPER_ACCELERATOR
#  if defined(CT2_WITH_ASCEND)
    constexpr Device device = Device::ASCEND;
#  elif defined(CT2_WITH_MLU)
    constexpr Device device = Device::MLU;
#  else
    constexpr Device device = Device::CUDA;
#  endif

    inline bool enabled() {
      static const bool on = read_bool_from_env("CT2_WHISPER_BATCH_OPT", true);
      return on;
    }
    inline bool compact_kv() {
#  if defined(CT2_WITH_MLU)
      // Preserve MLU batch order. Tail-row replacement can change token choices.
      return false;
#  else
      static const bool on = read_bool_from_env("CT2_WHISPER_COMPACT_KV", true);
      return enabled() && on;
#  endif
    }
    inline bool reduce_timestamps() {
      static const bool on = read_bool_from_env("CT2_WHISPER_BATCH_TIMESTAMPS", true);
      return enabled() && on;
    }
#endif
  }
}
