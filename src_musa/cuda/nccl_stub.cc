#include <stdexcept>

#include <mccl.h>

#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)

#include <dlfcn.h>
#define MCCL_LIBNAME "libmccl.so." STR(MCCL_MAJOR)

#include <spdlog/spdlog.h>

namespace ctranslate2 {

  template <typename Signature>
  static Signature load_symbol(void* handle, const char* name, const char* library_name) {
    void* symbol = dlsym(handle, name);
    if (!symbol)
      throw std::runtime_error("Cannot load symbol " + std::string(name)
                               + " from library " + std::string(library_name));
    return reinterpret_cast<Signature>(symbol);
  }
  static inline void log_mccl_version(void* handle) {
    using Signature = mcclResult_t(*)(int*);
    const auto mccl_get_version = load_symbol<Signature>(handle,
                                                            "mcclGetVersion",
                                                            MCCL_LIBNAME);
    int version = 0;
    mccl_get_version(&version);
    spdlog::info("Loaded mccl library version {}", version);
  }

  static void* get_so_handle() {
    static auto so_handle = []() {
      void* handle = dlopen(MCCL_LIBNAME, RTLD_LAZY);
      if (!handle)
        throw std::runtime_error("Library " + std::string(MCCL_LIBNAME)
                                 + " is not found or cannot be loaded");
      log_mccl_version(handle);
      return handle;
    }();
    return so_handle;
  }

  template <typename Signature>
  static Signature load_symbol(const char* name) {
    void* handle = get_so_handle();
    return load_symbol<Signature>(handle, name, MCCL_LIBNAME);
  }

}

extern "C" {
  mcclResult_t mcclGetUniqueId(mcclUniqueId* uniqueId) {
    using Signature = mcclResult_t(*)(mcclUniqueId* uniqueId);
    static auto func = ctranslate2::load_symbol<Signature>("mcclGetUniqueId");
    return func(uniqueId);
  }

  mcclResult_t mcclCommInitRank(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank) {
    using Signature = mcclResult_t(*)(mcclComm_t* comm, int nranks, mcclUniqueId commId, int rank);
    static auto func = ctranslate2::load_symbol<Signature>("mcclCommInitRank");
    return func(comm, nranks, commId, rank);
  }

  mcclResult_t mcclCommDestroy(mcclComm_t comm) {
    using Signature = mcclResult_t(*)(mcclComm_t comm);
    static auto func = ctranslate2::load_symbol<Signature>("mcclCommDestroy");
    return func(comm);
  }

  mcclResult_t mcclCommFinalize(mcclComm_t comm) {
    using Signature = mcclResult_t(*)(mcclComm_t comm);
    static auto func = ctranslate2::load_symbol<Signature>("mcclCommFinalize");
    return func(comm);
  }

  mcclResult_t mcclAllReduce(const void* sendbuff, void* recvbuff, size_t count,
                              mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream) {
    using Signature = mcclResult_t(*)(const void* sendbuff, void* recvbuff, size_t count,
                                      mcclDataType_t datatype, mcclRedOp_t op, mcclComm_t comm, musaStream_t stream);
    static auto func = ctranslate2::load_symbol<Signature>("mcclAllReduce");
    return func(sendbuff, recvbuff, count, datatype, op, comm, stream);
  }

  mcclResult_t mcclAllGather(const void* sendbuff, void* recvbuff, size_t sendcount,
                              mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream) {
    using Signature = mcclResult_t(*)(const void* sendbuff, void* recvbuff, size_t sendcount,
                                      mcclDataType_t datatype, mcclComm_t comm, musaStream_t stream);
    static auto func = ctranslate2::load_symbol<Signature>("mcclAllGather");
    return func(sendbuff, recvbuff, sendcount, datatype, comm, stream);
  }
}
