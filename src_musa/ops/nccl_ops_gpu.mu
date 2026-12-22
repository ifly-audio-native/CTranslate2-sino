#include "ctranslate2/ops/nccl_ops.h"
#ifdef CT2_WITH_TENSOR_PARALLEL
  #include <mccl.h>
  #include "cuda/utils.h"
#endif
#include "type_dispatch.h"

namespace ctranslate2 {
  namespace ops {

#ifdef CT2_WITH_TENSOR_PARALLEL
    mcclDataType_t getMcclDataTypeFromDataType(DataType type) {
      switch (type) {
        case DataType::BFLOAT16:
          return mcclBfloat16;
        case DataType::FLOAT16:
          return mcclFloat16;
        case DataType::FLOAT32:
          return mcclFloat32;
        case DataType::INT32:
          return mcclInt32;
        case DataType::INT8:
          return mcclInt8;
        default:
          throw std::invalid_argument("The current datatype " + std::to_string(static_cast<int>(type)) +
                                      " is not supported for the mode tensor parallel ");
      }
    }

    mcclRedOp_t redop_to_mccl_op(ReduceAll::RED_OP op) {
      switch (op) {
        case ReduceAll::RED_OP::SUM:
          return mcclSum;
        case ReduceAll::RED_OP::PROD:
          return mcclProd;
        case ReduceAll::RED_OP::MAX:
          return mcclMax;
        case ReduceAll::RED_OP::MIN:
          return mcclMin;
        case ReduceAll::RED_OP::AVG:
          return mcclAvg;
        default:
          throw std::runtime_error("the current reduce operation " + std::to_string(static_cast<int>(op)) + " is not supported");
      }
    }
#endif

    template <Device D, typename T>
    void ReduceAll::compute(const StorageView& input, StorageView& output) const {
#ifdef CT2_WITH_TENSOR_PARALLEL
      dim_t data_size = input.size();
      mcclComm_t comm = ScopedMPISetter::getNcclComm();
      mcclDataType_t mcclDataType = getMcclDataTypeFromDataType(input.dtype());
      mcclRedOp_t mcclOp = redop_to_mccl_op(_reduce_op);
      NCCL_CHECK(mcclAllReduce(input.data<T>(), output.data<T>(),
                               data_size, mcclDataType, mcclOp,
                               comm, cuda::get_cuda_stream()));

      musaStreamSynchronize(cuda::get_cuda_stream());
#endif
      (void)input;
      (void)output;
    }

    template <Device D, typename T>
    void GatherAll::compute(const StorageView& input, StorageView& output) const {
#ifdef CT2_WITH_TENSOR_PARALLEL
      dim_t data_size = input.size();
      mcclComm_t comm = ScopedMPISetter::getNcclComm();
      mcclDataType_t mcclDataType = getMcclDataTypeFromDataType(input.dtype());
      NCCL_CHECK(mcclAllGather(input.data<T>(), output.data<T>(),
                               data_size, mcclDataType,
                               comm, cuda::get_cuda_stream()));

      musaStreamSynchronize(cuda::get_cuda_stream());
#endif
      (void)input;
      (void)output;
    }
#define DECLARE_IMPL(T)                                                 \
        template void GatherAll::compute<Device::CUDA, T>(const StorageView&, \
                                                          StorageView&) const; \
        template void ReduceAll::compute<Device::CUDA, T>(const StorageView&, \
                                                          StorageView&) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)
  }
}
