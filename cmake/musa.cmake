if(WITH_TENSOR_PARALLEL OR WITH_CUDNN)
  message(FATAL_ERROR "This MUSA backend requires WITH_TENSOR_PARALLEL and WITH_CUDNN to be OFF")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
find_package(MUSA REQUIRED)

set(MUSA_ARCH "31" CACHE STRING "MUSA GPU architecture without the mp_ prefix")
set(MUSA_THRUST_INCLUDE_DIR "${MUSA_INCLUDE_DIRS}" CACHE PATH "Directory containing MUSA Thrust headers")
set(MUSA_CUB_INCLUDE_DIR "${MUSA_INCLUDE_DIRS}" CACHE PATH "Directory containing MUSA CUB headers")
if(NOT EXISTS "${MUSA_THRUST_INCLUDE_DIR}/thrust/iterator/counting_iterator.h"
   OR NOT EXISTS "${MUSA_CUB_INCLUDE_DIR}/cub/block/block_reduce.cuh")
  message(FATAL_ERROR "Set MUSA_THRUST_INCLUDE_DIR and MUSA_CUB_INCLUDE_DIR to the MUSA Thrust and CUB headers")
endif()

set(MUSA_HEADER_DIRS ${MUSA_THRUST_INCLUDE_DIR} ${MUSA_CUB_INCLUDE_DIR} ${MUSA_INCLUDE_DIRS})
list(REMOVE_DUPLICATES MUSA_HEADER_DIRS)
list(PREPEND PRIVATE_INCLUDE_DIRECTORIES
  "${CMAKE_CURRENT_SOURCE_DIR}/src_musa" ${MUSA_HEADER_DIRS})
list(FILTER SOURCES EXCLUDE REGEX "^src/ops/awq/")
add_compile_definitions(CT2_WITH_CUDA CT2_WITH_MUSA)

set(MUSA_FLAGS -O3 -std=c++17 "--musa-path=${MUSA_TOOLKIT_ROOT_DIR}"
  "--cuda-gpu-arch=mp_${MUSA_ARCH}" -fPIC -x musa -DCT2_WITH_MUSA -DCT2_WITH_CUDA)
if(MUSA_ARCH STREQUAL "31")
  add_compile_definitions(CT2_MUSA_WHISPER_MP31)
  list(APPEND MUSA_FLAGS -DCT2_MUSA_WHISPER_MP31)
  list(APPEND SOURCES src_musa/whisper_fast_path.cc)
endif()
foreach(dir IN ITEMS "${CMAKE_CURRENT_SOURCE_DIR}/src_musa" "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/third_party" ${MUSA_HEADER_DIRS})
  list(APPEND MUSA_FLAGS "-I${dir}")
endforeach()

if(WITH_FLASH_ATTN)
  if(NOT MUSA_ARCH STREQUAL "31")
    message(FATAL_ERROR "MATE FlashAttention requires mp_31")
  endif()
  set(MUSA_MATE_TVM_FFI_ROOT "" CACHE PATH "Root of the MUSA TVM-FFI package for MATE")
  if(NOT EXISTS "${MUSA_MATE_TVM_FFI_ROOT}/include/tvm/ffi/extra/musa/base.h"
     OR NOT EXISTS "${MUSA_MATE_TVM_FFI_ROOT}/lib/libtvm_ffi.so")
    message(FATAL_ERROR "Set MUSA_MATE_TVM_FFI_ROOT to the MUSA TVM-FFI package")
  endif()
  add_compile_definitions(CT2_WITH_FLASH_ATTN)
  list(REMOVE_ITEM CUDA_SOURCES src/ops/flash_attention_gpu.cu)
  list(APPEND SOURCES src_musa/ops/flash_attention_mate.cc)
endif()

# Use the ported kernels where present. The other source files use kernel syntax
# understood by mcc and the same backend-selected helpers as the MUSA kernels.
set(MUSA_OBJECTS)
file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/musa_objs")
foreach(source IN LISTS CUDA_SOURCES)
  if(source MATCHES "^src/ops/awq/")
    continue()
  endif()
  string(REGEX REPLACE "^src/" "src_musa/" ported_source "${source}")
  string(REGEX REPLACE "\\.cu$" ".mu" ported_source "${ported_source}")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${ported_source}")
    set(source "${ported_source}")
  endif()
  if(source MATCHES "\\.cc$")
    list(APPEND SOURCES "${source}")
    continue()
  endif()

  string(REPLACE "/" "_" object_name "${source}")
  set(input "${CMAKE_CURRENT_SOURCE_DIR}/${source}")
  set(object "${CMAKE_CURRENT_BINARY_DIR}/musa_objs/${object_name}.o")
  add_custom_command(
    OUTPUT "${object}"
    COMMAND "${MUSA_MCC_EXECUTABLE}" ${MUSA_FLAGS}
      -MMD -MF "${object}.d" -MT "${object}" -c "${input}" -o "${object}"
    DEPENDS "${input}"
    DEPFILE "${object}.d"
    COMMENT "Compiling MUSA: ${source}"
    VERBATIM
  )
  list(APPEND MUSA_OBJECTS "${object}")
endforeach()

execute_process(
  COMMAND "${MUSA_MCC_EXECUTABLE}" --print-file-name=libclang_rt.builtins-x86_64.a
  OUTPUT_VARIABLE MUSA_BUILTINS
  OUTPUT_STRIP_TRAILING_WHITESPACE
)
add_library(${PROJECT_NAME} ${SOURCES} ${MUSA_OBJECTS})
target_link_libraries(${PROJECT_NAME} PRIVATE
  ${MUBLAS_LIBRARY} ${MURAND_LIBRARY} ${MUSA_RUNTIME_LIBRARY} ${MUSA_DRIVER_LIBRARY})
if(WITH_FLASH_ATTN)
  target_include_directories(${PROJECT_NAME} SYSTEM PRIVATE
    "${MUSA_MATE_TVM_FFI_ROOT}/include")
  target_link_libraries(${PROJECT_NAME} PRIVATE
    "${MUSA_MATE_TVM_FFI_ROOT}/lib/libtvm_ffi.so")
endif()
if(EXISTS "${MUSA_BUILTINS}")
  target_link_libraries(${PROJECT_NAME} PRIVATE "${MUSA_BUILTINS}")
endif()
