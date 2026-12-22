#pragma once

#include <stdexcept>

#include "ctranslate2/devices.h"

#define UNSUPPORTED_DEVICE_CASE(DEVICE)                       \
  case DEVICE: {                                              \
    throw std::runtime_error("unsupported device " #DEVICE);  \
    break;                                                    \
  }

#define DEVICE_CASE(DEVICE, STMT)               \
  case DEVICE: {                                \
    constexpr Device D = DEVICE;                \
    STMT;                                       \
    break;                                      \
  }

#define SINGLE_ARG(...) __VA_ARGS__
#ifdef CT2_WITH_CUDA
#  define CUDA_DEVICE_CASE(STMTS) DEVICE_CASE(Device::CUDA, SINGLE_ARG(STMTS))
#else
#  define CUDA_DEVICE_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::CUDA)
#endif

#ifdef CT2_WITH_MPS
#  define MPS_DEVICE_CASE(STMTS) DEVICE_CASE(Device::MPS, SINGLE_ARG(STMTS))
#else
#  define MPS_DEVICE_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::MPS)
#endif

#ifdef CT2_WITH_MLU
#  define MLU_DEVICE_CASE(STMTS) DEVICE_CASE(Device::MLU, SINGLE_ARG(STMTS))
#else
#  define MLU_DEVICE_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::MLU)
#endif

#ifdef CT2_WITH_ASCEND
#  define ASCEND_DEVICE_CASE(STMTS) DEVICE_CASE(Device::ASCEND, SINGLE_ARG(STMTS))
#else
#  define ASCEND_DEVICE_CASE(STMTS) UNSUPPORTED_DEVICE_CASE(Device::ASCEND)
#endif

#define DEVICE_DISPATCH(DEVICE, STMTS)                 \
  switch (DEVICE) {                                    \
    CUDA_DEVICE_CASE(SINGLE_ARG(STMTS))                 \
    MPS_DEVICE_CASE(SINGLE_ARG(STMTS))                  \
    MLU_DEVICE_CASE(SINGLE_ARG(STMTS))                  \
    ASCEND_DEVICE_CASE(SINGLE_ARG(STMTS))               \
    DEVICE_CASE(Device::CPU, SINGLE_ARG(STMTS))         \
  }

#define GPU_DEVICE_DISPATCH(DEVICE, STMTS)             \
  switch (DEVICE) {                                    \
    CUDA_DEVICE_CASE(SINGLE_ARG(STMTS))                 \
    MPS_DEVICE_CASE(SINGLE_ARG(STMTS))                  \
    UNSUPPORTED_DEVICE_CASE(Device::ASCEND)             \
    UNSUPPORTED_DEVICE_CASE(Device::MLU)                \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }

#define HALF_DEVICE_DISPATCH(DEVICE, STMTS)            \
  switch (DEVICE) {                                    \
    CUDA_DEVICE_CASE(SINGLE_ARG(STMTS))                 \
    MPS_DEVICE_CASE(SINGLE_ARG(STMTS))                  \
    MLU_DEVICE_CASE(SINGLE_ARG(STMTS))                  \
    ASCEND_DEVICE_CASE(SINGLE_ARG(STMTS))               \
    UNSUPPORTED_DEVICE_CASE(Device::CPU)                \
  }
