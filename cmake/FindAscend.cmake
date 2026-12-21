# AscendCL and ACLNN C++ interfaces; no Python framework dependency.
set(ASCEND_ROOT "$ENV{ASCEND_HOME_PATH}" CACHE PATH "CANN toolkit root")
find_path(ASCEND_INCLUDE_DIR acl/acl.h HINTS
  ${ASCEND_ROOT} ${ASCEND_ROOT}/aarch64-linux
  /usr/local/Ascend/cann /usr/local/Ascend/cann/aarch64-linux
  /usr/local/Ascend/ascend-toolkit/latest
  PATH_SUFFIXES include)
get_filename_component(_ASCEND_PLATFORM_ROOT "${ASCEND_INCLUDE_DIR}" DIRECTORY)
foreach(_name ascendcl opapi nnopbase)
  string(TOUPPER "${_name}" _upper)
  find_library(ASCEND_${_upper}_LIBRARY NAMES ${_name}
    HINTS ${_ASCEND_PLATFORM_ROOT}/lib64 ${ASCEND_ROOT}/lib64
          ${ASCEND_ROOT}/aarch64-linux/lib64)
endforeach()
find_library(ASCEND_HAL_LIBRARY NAMES ascend_hal
  HINTS /usr/local/Ascend/driver/lib64/driver)
include(FindPackageHandleStandardArgs)
find_package_handle_standard_args(Ascend REQUIRED_VARS ASCEND_INCLUDE_DIR
  ASCEND_ASCENDCL_LIBRARY ASCEND_OPAPI_LIBRARY ASCEND_NNOPBASE_LIBRARY ASCEND_HAL_LIBRARY)
set(ASCEND_LIBRARIES ${ASCEND_ASCENDCL_LIBRARY} ${ASCEND_OPAPI_LIBRARY}
  ${ASCEND_NNOPBASE_LIBRARY} ${ASCEND_HAL_LIBRARY})
mark_as_advanced(ASCEND_INCLUDE_DIR ASCEND_ASCENDCL_LIBRARY ASCEND_OPAPI_LIBRARY
  ASCEND_NNOPBASE_LIBRARY ASCEND_HAL_LIBRARY)
