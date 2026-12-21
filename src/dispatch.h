#pragma once

#include "device_dispatch.h"
#include "type_dispatch.h"

#define DEVICE_AND_TYPE_DISPATCH(DEVICE, TYPE, STMTS)   \
  DEVICE_DISPATCH(DEVICE, TYPE_DISPATCH(TYPE, (STMTS)))


#define NON_FLOAT_CASE(NAME)                                            \
  default:                                                              \
    throw std::invalid_argument(NAME " only supports float types");     \


#if defined(CT2_WITH_CUDA) || defined(CT2_WITH_MPS) || defined(CT2_WITH_MLU) || defined(CT2_WITH_ASCEND)
#  define HALF_TYPE_CASE(NAME, DEVICE, STMTS)                              \
    TYPE_CASE(float16_t, {                                                 \
      if (DEVICE == Device::CPU)                                           \
        throw std::invalid_argument("FP16 " NAME " is only supported on GPU"); \
      HALF_DEVICE_DISPATCH(DEVICE, (STMTS));                                \
    })
#else
#  define HALF_TYPE_CASE(NAME, DEVICE, STMTS)
#endif

#if defined(CT2_WITH_CUDA) || defined(CT2_WITH_MPS)
#  define BFLOAT_TYPE_CASE(NAME, DEVICE, STMTS)                              \
    TYPE_CASE(bfloat16_t, {                                                \
      if (DEVICE != Device::CUDA && DEVICE != Device::MPS)                   \
        throw std::invalid_argument("BF16 " NAME " is only supported on GPU"); \
      GPU_DEVICE_DISPATCH(DEVICE, (STMTS));                                 \
    })
#else
#  define BFLOAT_TYPE_CASE(NAME, DEVICE, STMTS)
#endif

#define DEVICE_AND_FLOAT_DISPATCH(NAME, DEVICE, TYPE, STMTS)                 \
  switch (TYPE) {                                                          \
    TYPE_CASE(float, DEVICE_DISPATCH(DEVICE, (STMTS)))                      \
    HALF_TYPE_CASE(NAME, DEVICE, STMTS)                                    \
    BFLOAT_TYPE_CASE(NAME, DEVICE, STMTS)                                  \
    NON_FLOAT_CASE(NAME)                                                   \
  }
