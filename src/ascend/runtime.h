#pragma once

#include <acl/acl.h>
#include <cstddef>
#include <string>

namespace ctranslate2 { namespace ascend {
  void check(int status, const char* operation);
  int device_count();
  int current_device();
  void set_device(int index);
  aclrtStream stream();
  void synchronize();
  void* workspace(size_t bytes);
  void copy_bytes(const void* from, void* to, size_t bytes, aclrtMemcpyKind kind);
} }

#define ASCEND_CHECK(operation) ::ctranslate2::ascend::check((operation), #operation)
