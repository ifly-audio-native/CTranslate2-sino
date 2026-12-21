#pragma once

#include <cstddef>
#include <string>

#include "ctranslate2/devices.h"

namespace ctranslate2 {
  namespace mlu {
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
