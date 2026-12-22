#include "tensor.h"
#include "ctranslate2/primitives.h"
#include <cmath>
#include <type_traits>
#include <aclnnop/aclnn_abs.h>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_amax.h>
#include <aclnnop/aclnn_arange.h>
#include <aclnnop/aclnn_argmax.h>
#include <aclnnop/aclnn_baddbmm.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_cos.h>
#include <aclnnop/aclnn_exp.h>
#include <aclnnop/aclnn_fill_scalar.h>
#include <aclnnop/aclnn_gelu_v2.h>
#include <aclnnop/aclnn_log.h>
#include <aclnnop/aclnn_logsumexp.h>
#include <aclnnop/aclnn_lt_scalar.h>
#include <aclnnop/aclnn_matmul.h>
#include <aclnnop/aclnn_maximum.h>
#include <aclnnop/aclnn_minimum.h>
#include <aclnnop/aclnn_mul.h>
#include <aclnnop/aclnn_permute.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_relu.h>
#include <aclnnop/aclnn_s_where.h>
#include <aclnnop/aclnn_scatter.h>
#include <aclnnop/aclnn_sigmoid.h>
#include <aclnnop/aclnn_silu.h>
#include <aclnnop/aclnn_sin.h>
#include <aclnnop/aclnn_sub.h>
#include <aclnnop/aclnn_tanh.h>

namespace ctranslate2 {
  using ascend::Tensor;
  using ascend::Scalar;
  using ascend::IntArray;

  template<typename T> constexpr DataType dtype() { return DataTypeToEnum<T>::value; }
#define ASCEND_TEMPLATE template<> template<typename T>

  ASCEND_TEMPLATE T primitives<Device::ASCEND>::at(const T* x, dim_t index) {
    T result;
    ascend::copy_bytes(x + index, &result, sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
    return result;
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::copy(const T* x, T* y, dim_t size) {
    ascend::copy_bytes(x, y, size * sizeof(T), ACL_MEMCPY_DEVICE_TO_DEVICE);
  }
  template<> template<typename T>
  void cross_device_primitives<Device::CPU, Device::ASCEND>::copy(const T* x, T* y, dim_t size) {
    ascend::copy_bytes(x, y, size * sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE);
  }
  template<> template<typename T>
  void cross_device_primitives<Device::ASCEND, Device::CPU>::copy(const T* x, T* y, dim_t size) {
    ascend::copy_bytes(x, y, size * sizeof(T), ACL_MEMCPY_DEVICE_TO_HOST);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::strided_fill(T* x, T value, dim_t stride, dim_t size) {
    if (!size) return;
    Tensor out(x, dtype<T>(), {size}, {stride}); Scalar number(value);
    ACLNN_RUN(aclnnInplaceFillScalar, out, number);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::fill(T* x, T value, dim_t size) {
    strided_fill(x, value, 1, size);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::indexed_fill(T* x, T value, const int32_t* ids, dim_t size) {
    if (!size) return;
    // The API does not carry the target extent. Resolve only the index maximum
    // on device and read back one scalar, rather than copying target scores.
    const dim_t extent = primitives<Device::ASCEND>::max(ids, size) + 1;
    Tensor out(x, dtype<T>(), {extent}), indices(ids, DataType::INT32, {size});
    Scalar number(value);
    // Scatter writes exactly the selected elements, avoiding CANN's expensive
    // IndexFill path for sparse token suppression at each decode step.
    ACLNN_RUN(aclnnInplaceScatterValue, out, 0, indices, number, 0);
  }
  template<> template<typename U, typename V>
  void primitives<Device::ASCEND>::convert(const U* x, V* y, dim_t size) {
    if (!size) return;
    Tensor input(x, dtype<U>(), {size}), output(y, dtype<V>(), {size});
    ACLNN_RUN(aclnnCast, input, ascend::acl_type(dtype<V>()), output);
  }

#define BINARY(NAME, OP, ...) \
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::NAME(const T* a, const T* b, T* c, dim_t size) { \
    if (!size) return; \
    Tensor x(a, dtype<T>(), {size}), y(b, dtype<T>(), {size}), z(c, dtype<T>(), {size}); \
    Scalar one(int32_t(1)); \
    ACLNN_RUN(OP, x, y, ##__VA_ARGS__, z); \
  }
  BINARY(add, aclnnAdd, one)
  BINARY(sub, aclnnSub, one)
  BINARY(mul, aclnnMul)
  BINARY(max, aclnnMaximum)
  BINARY(min, aclnnMinimum)
#undef BINARY
#define SCALAR_OP(NAME, OP, ...) \
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::NAME(T number, const T* x, T* y, dim_t size) { \
    if (!size) return; \
    Tensor input(x, dtype<T>(), {size}), output(y, dtype<T>(), {size}); \
    Scalar scalar(number), one(int32_t(1)); \
    ACLNN_RUN(OP, input, scalar, ##__VA_ARGS__, output); \
  }
  SCALAR_OP(add, aclnnAdds, one)
  SCALAR_OP(mul, aclnnMuls)
  SCALAR_OP(max, aclnnClampMin)
  SCALAR_OP(min, aclnnClampMax)
#undef SCALAR_OP

  template<typename T> static void broadcast_add(const T* a, const T* b, T* c,
                                                  Shape a_shape, Shape b_shape) {
    Tensor x(a,dtype<T>(),a_shape), y(b,dtype<T>(),b_shape), z(c,dtype<T>(),b_shape);
    Scalar one(int32_t(1)); ACLNN_RUN(aclnnAdd,x,y,one,z);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::add_batch_broadcast(const T* a, const T* b, T* c, dim_t as, dim_t bs) {
    if (bs) broadcast_add(a,b,c,{1,as},{bs/as,as});
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::add_depth_broadcast(const T* a, const T* b, T* c, dim_t as, dim_t bs) {
    if (bs) broadcast_add(a,b,c,{as,1},{as,bs/as});
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::add_block_broadcast(const T* a, const T* b, T* c, dim_t block, dim_t as, dim_t bs) {
    if (bs) broadcast_add(a,b,c,{1,as,1},{bs/as/block,as,block});
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::mul_batch_broadcast(const T* a, const T* b, T* c, dim_t as, dim_t bs) {
    if (!bs) return;
    Tensor x(a,dtype<T>(),{1,as}),y(b,dtype<T>(),{bs/as,as}),z(c,dtype<T>(),{bs/as,as});
    ACLNN_RUN(aclnnMul,x,y,z);
  }
#define UNARY(NAME, OP, ...) \
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::NAME(const T* x, T* y, dim_t size) { \
    if (!size) return; \
    Tensor input(x,dtype<T>(),{size}), output(y,dtype<T>(),{size}); \
    ACLNN_RUN(OP,input,##__VA_ARGS__,output); \
  }
  UNARY(exp,aclnnExp)
  UNARY(log,aclnnLog)
  UNARY(cos,aclnnCos)
  UNARY(sin,aclnnSin)
  UNARY(tanh,aclnnTanh)
  UNARY(relu,aclnnRelu)
  UNARY(gelu,aclnnGeluV2,0)
  UNARY(gelu_tanh,aclnnGeluV2,1)
  UNARY(sigmoid,aclnnSigmoid)
  UNARY(swish,aclnnSilu)
#undef UNARY
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::gelu_sigmoid(const T* x, T* y, dim_t size) {
    StorageView temporary({size},dtype<T>(),Device::ASCEND);
    mul(T(1.702),x,temporary.data<T>(),size);
    sigmoid(temporary.data<T>(),temporary.data<T>(),size);
    mul(x,temporary.data<T>(),y,size);
  }
  ASCEND_TEMPLATE T primitives<Device::ASCEND>::sum(const T* x, dim_t size) {
    StorageView result({},dtype<T>(),Device::ASCEND);
    Tensor input(x,dtype<T>(),{size}), output(result); IntArray axes({0});
    ACLNN_RUN(aclnnReduceSum,input,axes,false,ascend::acl_type(dtype<T>()),output);
    return at(result.data<T>(),0);
  }
  ASCEND_TEMPLATE T primitives<Device::ASCEND>::max(const T* x, dim_t size) {
    StorageView result({},dtype<T>(),Device::ASCEND);
    Tensor input(x,dtype<T>(),{size}), output(result); IntArray axes({0});
    ACLNN_RUN(aclnnAmax,input,axes,false,output);
    return at(result.data<T>(),0);
  }
  ASCEND_TEMPLATE T primitives<Device::ASCEND>::amax(const T* x, dim_t size) {
    StorageView absolute({size},dtype<T>(),Device::ASCEND);
    Tensor input(x,dtype<T>(),{size}), output(absolute);
    ACLNN_RUN(aclnnAbs,input,output);
    return max(absolute.data<T>(),size);
  }
  ASCEND_TEMPLATE dim_t primitives<Device::ASCEND>::max_element(const T* x, dim_t size) {
    StorageView storage({2},DataType::INT32,Device::ASCEND);
    Tensor out(storage.buffer(),ACL_INT64,{});
    Tensor input(x,dtype<T>(),{size});
    ACLNN_RUN(aclnnArgMax,input,0,false,out);
    dim_t result;
    ascend::copy_bytes(storage.buffer(),&result,sizeof(result),ACL_MEMCPY_DEVICE_TO_HOST);
    return result;
  }
  ASCEND_TEMPLATE float primitives<Device::ASCEND>::logsumexp(const T* x, dim_t size) {
    StorageView fp32({size},DataType::FLOAT32,Device::ASCEND), result({},DataType::FLOAT32,Device::ASCEND);
    convert(x,fp32.data<float>(),size);
    Tensor input(fp32), output(result); IntArray axes({0});
    ACLNN_RUN(aclnnLogSumExp,input,axes,false,output);
    return at(result.data<float>(),0);
  }
  template<typename T> static void permute(const T* a,const dim_t* dims,const dim_t* perm,dim_t rank,T* b) {
    Shape in_shape(dims,dims+rank),out_shape;
    for(dim_t i=0;i<rank;++i) out_shape.push_back(dims[perm[i]]);
    Tensor input(a,dtype<T>(),in_shape), output(b,dtype<T>(),out_shape);
    IntArray axes(Shape(perm,perm+rank));
    ACLNN_RUN(aclnnPermute,input,axes,output);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::transpose_2d(const T* a,const dim_t* dims,T* b) {
    const dim_t perm[]{1,0}; permute(a,dims,perm,2,b);
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::transpose_3d(const T* a,const dim_t* dims,const dim_t* axes,T* b) { permute(a,dims,axes,3,b); }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::transpose_4d(const T* a,const dim_t* dims,const dim_t* axes,T* b) { permute(a,dims,axes,4,b); }

  static void matmul_with_coefficients(const Tensor& x, const Tensor& y, Tensor& target,
                                      const Shape& shape, dim_t k, DataType output_type,
                                      float alpha, float beta) {
    if (alpha == 1 && beta == 0) {
      ACLNN_RUN(aclnnMatmul,x,y,target,0);
      return;
    }
    if (shape.size() == 3 && output_type == DataType::FLOAT16 && beta == 0
        && alpha != 0 && std::isfinite(alpha)) {
      // CANN applies alpha to the FP32 batch product before the final FP16
      // rounding. This combines attention's Matmul/Muls/Cast while retaining
      // finite scaled results even when the unscaled product exceeds FP16.
      // beta==0 also makes a newly allocated (possibly NaN) target safe as self.
      Scalar scale(alpha), zero(float(0));
      ACLNN_RUN(aclnnBaddbmm,target,x,y,zero,scale,target,0);
      return;
    }
    // Keep the product and coefficients in FP32 until the final output cast.
    // Rounding A @ B to FP16 first can overflow before alpha or beta makes the
    // final result representable. This also preserves arbitrary output strides.
    StorageView product(shape,DataType::FLOAT32,Device::ASCEND);
    Tensor result(product);
    if (shape.size() == 2 && output_type != DataType::FLOAT32) {
      // CANN 8.5's 2D path requires matching input/output dtypes, unlike its
      // batched path. Promote operands for this coefficient-sensitive case.
      StorageView left({shape[0],k},DataType::FLOAT32,Device::ASCEND);
      StorageView right({k,shape[1]},DataType::FLOAT32,Device::ASCEND);
      Tensor a(left),b(right);
      ACLNN_RUN(aclnnCast,x,ACL_FLOAT,a);
      ACLNN_RUN(aclnnCast,y,ACL_FLOAT,b);
      ACLNN_RUN(aclnnMatmul,a,b,result,0);
    } else {
      ACLNN_RUN(aclnnMatmul,x,y,result,0);
    }
    primitives<Device::ASCEND>::mul(alpha,product.data<float>(),product.data<float>(),product.size());
    if (beta != 0) {
      StorageView previous(shape,DataType::FLOAT32,Device::ASCEND);
      Tensor p(previous);
      ACLNN_RUN(aclnnCast,target,ACL_FLOAT,p);
      primitives<Device::ASCEND>::mul(beta,previous.data<float>(),previous.data<float>(),previous.size());
      primitives<Device::ASCEND>::add(previous.data<float>(),product.data<float>(),product.data<float>(),product.size());
    }
    ACLNN_RUN(aclnnCast,result,ascend::acl_type(output_type),target);
  }

  template<> template<typename In,typename Out>
  void primitives<Device::ASCEND>::gemm(bool packed_a,bool packed_b,bool ta,bool tb,
    dim_t m,dim_t n,dim_t k,float alpha,const In* a,dim_t lda,const In* b,dim_t ldb,
    float beta,Out* c,dim_t ldc,const Out* compensation) {
    if constexpr (!std::is_same<In,Out>::value) {
      throw std::invalid_argument("Ascend quantized GEMM is not supported");
    } else {
      if(packed_a || packed_b || compensation) throw std::invalid_argument("Ascend packed/quantized GEMM is not supported");
      Tensor x(a,dtype<In>(),{m,k},{ta?1:lda,ta?lda:1});
      Tensor y(b,dtype<In>(),{k,n},{tb?1:ldb,tb?ldb:1});
      Tensor z(c,dtype<Out>(),{m,n},{ldc,1});
      matmul_with_coefficients(x,y,z,{m,n},k,dtype<Out>(),alpha,beta);
    }
  }
  template<> template<typename In,typename Out>
  void primitives<Device::ASCEND>::gemm_batch_strided(bool ta,bool tb,dim_t m,dim_t n,dim_t k,
    float alpha,const In* a,dim_t lda,dim_t sa,const In* b,dim_t ldb,dim_t sb,
    float beta,Out* c,dim_t ldc,dim_t sc,dim_t batch) {
    if constexpr (!std::is_same<In,Out>::value) {
      throw std::invalid_argument("Ascend quantized batched GEMM is not supported");
    } else {
      Tensor x(a,dtype<In>(),{batch,m,k},{sa,ta?1:lda,ta?lda:1});
      Tensor y(b,dtype<In>(),{batch,k,n},{sb,tb?1:ldb,tb?ldb:1});
      Tensor z(c,dtype<Out>(),{batch,m,n},{sc,ldc,1});
      matmul_with_coefficients(x,y,z,{batch,m,n},k,dtype<Out>(),alpha,beta);
    }
  }
  ASCEND_TEMPLATE dim_t primitives<Device::ASCEND>::gemm_pack_b(const T*,bool,dim_t,dim_t,float,T*) { return 0; }
  template<> void primitives<Device::ASCEND>::compute_u8_compensation(const int8_t*,bool,dim_t,dim_t,float,int32_t*) {
    throw std::invalid_argument("Ascend INT8 compensation is not supported");
  }
  template<> void primitives<Device::ASCEND>::prepare_length_mask(const int32_t* lengths,
    dim_t batch,dim_t heads,dim_t queries,bool causal,bool multi_query,int32_t* mask) {
    StorageView steps({queries},DataType::INT32,Device::ASCEND);
    Tensor range(steps); Scalar start{int32_t(1)},end{int32_t(queries+1)},step{int32_t(1)};
    ACLNN_RUN(aclnnArange,start,end,step,range);
    Tensor lens(lengths,DataType::INT32,multi_query?Shape{batch,queries,heads}:Shape{batch,heads,queries},{1,0,0});
    Tensor out(mask,DataType::INT32,multi_query?Shape{batch,queries,heads}:Shape{batch,heads,queries});
    if (causal) {
      Tensor q(steps.buffer(),DataType::INT32,multi_query?Shape{1,queries,1}:Shape{1,1,queries});
      ACLNN_RUN(aclnnMinimum,lens,q,out);
    } else {
      StorageView zero({1},int32_t(0),Device::ASCEND); Tensor z(zero); Scalar one(int32_t(1));
      ACLNN_RUN(aclnnAdd,lens,z,one,out);
    }
  }
  ASCEND_TEMPLATE void primitives<Device::ASCEND>::penalize_previous_tokens(T* scores,
    const T* prev,const int32_t* ids,T penalty,dim_t batch,dim_t length,dim_t vocab) {
    StorageView neg({batch,length},dtype<T>(),Device::ASCEND),pos(neg.shape(),dtype<T>(),Device::ASCEND);
    StorageView adjusted(neg.shape(),dtype<T>(),Device::ASCEND), condition(neg.shape(),DataType::INT8,Device::ASCEND);
    mul(penalty,prev,neg.data<T>(),batch*length);
    mul(T(T(1)/penalty),prev,pos.data<T>(),batch*length);
    Tensor previous(prev,dtype<T>(),{batch,length}), lt(condition.buffer(),ACL_BOOL,condition.shape());
    Scalar zero(float(0)); ACLNN_RUN(aclnnLtScalar,previous,zero,lt);
    Tensor n(neg),p(pos),out(adjusted); ACLNN_RUN(aclnnSWhere,lt,n,p,out);
    Tensor target(scores,dtype<T>(),{batch,vocab}),indices(ids,DataType::INT32,{batch,length});
    ACLNN_RUN(aclnnInplaceScatter,target,1,indices,out,0);
  }

#define DECLARE_IMPL(T)                                                 \
  template T                                                            \
  primitives<Device::ASCEND>::at(const T* x, dim_t index);                 \
  template void                                                         \
  primitives<Device::ASCEND>::fill(T* x, T a, dim_t size);                 \
  template void                                                         \
  primitives<Device::ASCEND>::strided_fill(T* x, T a, dim_t inc_x, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::indexed_fill(T*, T, const int32_t*, dim_t);  \
  template void                                                         \
  primitives<Device::ASCEND>::copy(const T* x, T* y, dim_t size);          \
  template T                                                            \
  primitives<Device::ASCEND>::sum(const T* array, dim_t size);             \
  template dim_t                                                        \
  primitives<Device::ASCEND>::max_element(const T* array, dim_t size);     \
  template T                                                            \
  primitives<Device::ASCEND>::max(const T* array, dim_t size);             \
  template void                                                         \
  primitives<Device::ASCEND>::add(T a, const T* x, T* y, dim_t size);      \
  template void                                                         \
  primitives<Device::ASCEND>::add_batch_broadcast(const T* a, const T* b, T* c, \
                                               dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::ASCEND>::add_depth_broadcast(const T* a, const T* b, T* c, \
                                               dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::ASCEND>::add_block_broadcast(const T* a, const T* b, T* c, \
                                               dim_t block, dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::ASCEND>::min(T a, const T* x, T* y, dim_t size);      \
  template void                                                         \
  primitives<Device::ASCEND>::max(T a, const T* x, T* y, dim_t size);     \
  template void                                                         \
  primitives<Device::ASCEND>::mul_batch_broadcast(const T* a, const T* b, T* c, \
                                               dim_t a_size, dim_t b_size); \
  template void                                                         \
  primitives<Device::ASCEND>::penalize_previous_tokens(T*,                 \
                                                    const T*,           \
                                                    const int32_t*,     \
                                                    T,                  \
                                                    dim_t,              \
                                                    dim_t,              \
                                                    dim_t);             \
  template void                                                         \
  primitives<Device::ASCEND>::transpose_2d(const T* a,                     \
                                        const dim_t* dims,              \
                                        T* b);                          \
  template void                                                         \
  primitives<Device::ASCEND>::transpose_3d(const T* a,                     \
                                        const dim_t* dims,              \
                                        const dim_t* perm,              \
                                        T* b);                          \
  template void                                                         \
  primitives<Device::ASCEND>::transpose_4d(const T* a,                     \
                                        const dim_t* dims,              \
                                        const dim_t* perm,              \
                                        T* b);

  DECLARE_ALL_TYPES(DECLARE_IMPL)

#define DECLARE_IMPL_NO_FLOAT(T)                                        \
  template T                                                            \
  primitives<Device::ASCEND>::amax(const T* array, dim_t size);            \
  template void                                                         \
  primitives<Device::ASCEND>::add(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::sub(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::min(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::max(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::mul(const T* a, const T* b, T* c, dim_t size); \
  template void                                                         \
  primitives<Device::ASCEND>::mul(T a, const T* x, T* y, dim_t size);

  DECLARE_IMPL_NO_FLOAT(float)
  DECLARE_IMPL_NO_FLOAT(int8_t)
  DECLARE_IMPL_NO_FLOAT(int16_t)
  DECLARE_IMPL_NO_FLOAT(int32_t)
  DECLARE_IMPL_NO_FLOAT(float16_t)
  DECLARE_IMPL_NO_FLOAT(bfloat16_t)


#define CONVERT_TO(SRC,DST) template void primitives<Device::ASCEND>::convert(const SRC*,DST*,dim_t);
#define CONVERT_FROM(SRC) \
  CONVERT_TO(SRC,float) CONVERT_TO(SRC,float16_t) CONVERT_TO(SRC,bfloat16_t) \
  CONVERT_TO(SRC,int8_t) CONVERT_TO(SRC,int16_t) CONVERT_TO(SRC,int32_t)
DECLARE_ALL_TYPES(CONVERT_FROM)
#define FLOAT_IMPL(T) \
 template void primitives<Device::ASCEND>::exp(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::log(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::cos(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::sin(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::tanh(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::relu(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::gelu(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::gelu_tanh(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::gelu_sigmoid(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::sigmoid(const T*,T*,dim_t); \
 template void primitives<Device::ASCEND>::swish(const T*,T*,dim_t); \
 template float primitives<Device::ASCEND>::logsumexp(const T*,dim_t);
FLOAT_IMPL(float)
FLOAT_IMPL(float16_t)
#define CROSS_IMPL(T) \
 template void cross_device_primitives<Device::CPU,Device::ASCEND>::copy(const T*,T*,dim_t); \
 template void cross_device_primitives<Device::ASCEND,Device::CPU>::copy(const T*,T*,dim_t);
DECLARE_ALL_TYPES(CROSS_IMPL)
#define GEMM_IMPL(IN,OUT) \
 template void primitives<Device::ASCEND>::gemm(bool,bool,bool,bool,dim_t,dim_t,dim_t,float,const IN*,dim_t,const IN*,dim_t,float,OUT*,dim_t,const OUT*); \
 template void primitives<Device::ASCEND>::gemm_batch_strided(bool,bool,dim_t,dim_t,dim_t,float,const IN*,dim_t,dim_t,const IN*,dim_t,dim_t,float,OUT*,dim_t,dim_t,dim_t);
GEMM_IMPL(float,float)
GEMM_IMPL(float16_t,float16_t)
GEMM_IMPL(int8_t,int32_t)

}
