#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <string>

namespace ctranslate2 { namespace ascend {
  void check(int status, const char* operation);
  bool whisper_batch_enabled();
  void encoder_phase(bool enabled, size_t width);
  int device_count();
  int current_device();
  void set_device(int index);
  aclrtStream stream();
  void synchronize();
  void* workspace(size_t bytes, aclrtStream bound_stream);
  void copy_bytes(const void* from, void* to, size_t bytes, aclrtMemcpyKind kind);
} }

#define ASCEND_CHECK(operation) ::ctranslate2::ascend::check((operation), #operation)
