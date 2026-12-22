#include "ascend/tensor.h"
#include "ctranslate2/ops/ops.h"
#include "ctranslate2/random.h"
#include "ctranslate2/ops/flash_attention.h"
#include "ctranslate2/ops/nccl_ops.h"
#include <limits>
#include <memory>
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_arange.h>
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_cat.h>
#include <aclnnop/aclnn_convolution.h>
#include <aclnnop/aclnn_cumsum.h>
#include <aclnnop/aclnn_gather.h>
#include <aclnnop/aclnn_gather_v2.h>
#include <aclnnop/aclnn_ge_scalar.h>
#include <aclnnop/aclnn_ge_tensor.h>
#include <aclnnop/aclnn_layer_norm.h>
#include <aclnnop/aclnn_logsoftmax.h>
#include <aclnnop/aclnn_masked_fill_scalar.h>
#include <aclnnop/aclnn_median.h>
#include <aclnnop/aclnn_multinomial.h>
#include <aclnnop/aclnn_reduce_sum.h>
#include <aclnnop/aclnn_repeat.h>
#include <aclnnop/aclnn_scatter.h>
#include <aclnnop/aclnn_slice.h>
#include <aclnnop/aclnn_softmax.h>
#include <aclnnop/aclnn_sort.h>
#include <aclnnop/aclnn_topk.h>
#include <aclnnop/aclnn_uniform.h>

namespace ctranslate2 { namespace ops {
  using ascend::Tensor;
  using ascend::Scalar;
  using ascend::IntArray;

  template<Device D,typename T>
  void BiasAdd::compute(const StorageView& value,const StorageView& bias,StorageView& output,const StorageView* residual) const {
    const dim_t axis=_axis<0?value.rank()+_axis:_axis;
    dim_t width=1;
    for(dim_t i=axis+1;i<value.rank();++i) width*=value.dim(i);
    primitives<D>::add_block_broadcast(bias.data<T>(),value.data<T>(),output.data<T>(),width,bias.size(),value.size());
    if(residual) Add()(*residual,output,output);
    if(_activation_type) get_activation_op(*_activation_type)(output,output);
  }
  template<Device D,typename T>
  void SoftMax::compute(const StorageView& input,const StorageView* lengths,StorageView& output) const {
    const dim_t depth=input.dim(-1),rows=input.size()/depth;
    StorageView filtered(input.dtype(),D),mask(DataType::INT8,D);
    const StorageView* source=&input;
    if(lengths) {
      mask.resize({rows,depth});
      filtered=input;
      StorageView device_lengths=lengths->to(D);
      StorageView range({depth},DataType::INT32,D);
      Tensor r(range); Scalar start{int32_t(0)},end{int32_t(depth)},step{int32_t(1)};
      ACLNN_RUN(aclnnArange,start,end,step,r);
      Tensor columns(range.buffer(),DataType::INT32,{1,depth});
      Tensor limits(device_lengths.buffer(),DataType::INT32,{rows,1});
      Tensor condition(mask.buffer(),ACL_BOOL,mask.shape());
      ACLNN_RUN(aclnnGeTensor,columns,limits,condition);
      Tensor x(filtered.buffer(),filtered.dtype(),{rows,depth});
      Scalar negative(std::numeric_limits<float>::lowest());
      ACLNN_RUN(aclnnInplaceMaskedFillScalar,x,condition,negative);
      source=&filtered;
    }
    Tensor x(source->buffer(),source->dtype(),{rows,depth}),y(output.buffer(),output.dtype(),{rows,depth});
    if(_log) ACLNN_RUN(aclnnLogSoftmax,x,-1,y);
    else ACLNN_RUN(aclnnSoftmax,x,-1,y);
    if(lengths) {
      Tensor condition(mask.buffer(),ACL_BOOL,mask.shape());
      Scalar fill(_log?-std::numeric_limits<float>::infinity():float(0));
      ACLNN_RUN(aclnnInplaceMaskedFillScalar,y,condition,fill);
    }
  }
  template<Device D,typename T>
  void LayerNorm::compute(const StorageView* beta,const StorageView* gamma,const StorageView& input,
    dim_t,dim_t outer,dim_t axis_size,dim_t inner,StorageView& output) const {
    const Shape shape{outer,inner,axis_size}, strides{axis_size*inner,1,inner};
    Tensor x(input.buffer(),input.dtype(),shape,strides),y(output.buffer(),output.dtype(),shape,strides);
    IntArray normalized({axis_size});
    std::unique_ptr<Tensor> b,g;
    if(beta) b=std::make_unique<Tensor>(*beta);
    if(gamma) g=std::make_unique<Tensor>(*gamma);
    ACLNN_RUN(aclnnLayerNorm,x,normalized,g?g->value:nullptr,b?b->value:nullptr,
              double(_epsilon),y,nullptr,nullptr);
  }
  template<Device D,typename T>
  void Conv1D::compute(const StorageView& input,const StorageView& weight,const StorageView* bias,
    StorageView& output,const StorageView* qscale) const {
    if(qscale) throw std::invalid_argument("Ascend quantized Conv1D is not supported");
    // Represent NCW as NCHW with H=1; the public StorageView shape stays NCW.
    Tensor x(input.buffer(),input.dtype(),{input.dim(0),input.dim(1),1,input.dim(2)},{},ACL_FORMAT_NCHW);
    Tensor w(weight.buffer(),weight.dtype(),{weight.dim(0),weight.dim(1),1,weight.dim(2)},{},ACL_FORMAT_NCHW);
    Tensor y(output.buffer(),output.dtype(),{output.dim(0),output.dim(1),1,output.dim(2)},{},ACL_FORMAT_NCHW);
    IntArray stride({1,_stride}),padding({0,_padding}),dilation({1,_dilation}),out_padding({0,0});
    std::unique_ptr<Tensor> b;
    if(bias) b=std::make_unique<Tensor>(*bias);
    ACLNN_RUN(aclnnConvolution,x,w,b?b->value:nullptr,stride,padding,dilation,false,out_padding,_groups,y,0);
    if(_activation_type) get_activation_op(*_activation_type)(output,output);
  }
  template<Device D,typename T>
  void Concat::compute(const std::vector<const StorageView*>& inputs,StorageView& output) const {
    std::vector<std::unique_ptr<Tensor>> views; std::vector<const aclTensor*> tensors;
    for(const auto* input:inputs) {
      if(!input->size()) continue;
      views.emplace_back(std::make_unique<Tensor>(*input));tensors.push_back(views.back()->value);
    }
    if(!output.size()) return;
    auto* list=aclCreateTensorList(tensors.data(),tensors.size());
    if (!list) throw std::runtime_error("aclCreateTensorList failed");
    // aclDestroyTensorList owns and destroys its child tensor descriptors.
    for (auto& view : views) view->value = nullptr;
    const auto deleter=[](aclTensorList* value) { aclDestroyTensorList(value); };
    std::unique_ptr<aclTensorList,decltype(deleter)> owner(list,deleter);
    Tensor y(output); ACLNN_RUN(aclnnCat,list,int64_t(_axis),y);
  }
  template<Device D,typename T>
  void Split::compute(const StorageView& input,std::vector<StorageView*>& outputs) const {
    dim_t start=0,axis=_axis<0?input.rank()+_axis:_axis;
    // Singleton leading dimensions make each slice contiguous, including the
    // decoder's [1, 3*heads, 1, head_size] QKV projection. Keep owned outputs,
    // but copy on the stream instead of launching one Slice kernel per output.
    if(input.size()==input.dim(axis)*input.stride(axis)) {
      for(auto* output:outputs) {
        if(output->size())
          primitives<D>::copy(input.data<T>()+start,output->data<T>(),output->size());
        start+=output->size();
      }
      return;
    }
    Tensor x(input);
    for(auto* output:outputs) {
      if(output->size()) { Tensor y(*output); ACLNN_RUN(aclnnSlice,x,axis,start,start+output->dim(axis),1,y); }
      start+=output->dim(axis);
    }
  }
  template<Device D,typename T>
  void Slide::compute(const StorageView& input,StorageView& output,const dim_t& index) const {
    if(!output.size()) return;
    dim_t axis=_axis<0?input.rank()+_axis:_axis;
    if(input.size()==input.dim(axis)*input.stride(axis)
       && output.dim(axis)<=input.dim(axis)-index) {
      primitives<D>::copy(input.data<T>()+index*input.stride(axis),output.data<T>(),output.size());
      return;
    }
    Tensor x(input),y(output); ACLNN_RUN(aclnnSlice,x,axis,index,index+output.dim(axis),1,y);
  }
  template<Device D,typename T>
  void Gather::compute(const StorageView& data,const StorageView& indices,dim_t axis,dim_t batch_dims,StorageView& output) const {
    if(axis!=batch_dims) throw std::invalid_argument("Ascend Gather requires axis == batch_dims");
    if(!output.size()) return;
    StorageView ids=indices.to(D);
    Tensor x(data),idx(ids),y(output);
    if(batch_dims==0) {
      ACLNN_RUN(aclnnGatherV2,x,axis,idx,y);
    } else {
      const dim_t batches=data.size()/data.stride(axis-1);
      const dim_t items=ids.size()/batches,extent=data.dim(axis),width=data.stride(axis);
      // Linearize each batch's gather axis, offset indices on device.
      StorageView offsets({batches},DataType::INT32,D), adjusted(ids.shape(),DataType::INT32,D);
      Tensor o(offsets); Scalar start{int32_t(0)},end{int32_t(batches)},step{int32_t(1)};
      ACLNN_RUN(aclnnArange,start,end,step,o);
      primitives<D>::mul(int32_t(extent),offsets.data<int32_t>(),offsets.data<int32_t>(),batches);
      Tensor input_ids(ids.buffer(),DataType::INT32,{batches,items}),off(offsets.buffer(),DataType::INT32,{batches,1});
      Tensor flat_ids(adjusted.buffer(),DataType::INT32,{batches,items});Scalar one(int32_t(1));
      ACLNN_RUN(aclnnAdd,input_ids,off,one,flat_ids);
      Tensor values(data.buffer(),data.dtype(),{batches*extent,width});
      Tensor linear_ids(adjusted.buffer(),DataType::INT32,{batches*items});
      Tensor result(output.buffer(),output.dtype(),{batches*items,width});
      ACLNN_RUN(aclnnGatherV2,values,0,linear_ids,result);
    }
  }
  template<Device D,typename T,typename I>
  void TopK::compute(const StorageView& input,StorageView& values,StorageView& indices) const {
    // ACLNN returns int64 indices; CT2 exposes int32 indices.
    StorageView ids({indices.size()*2},DataType::INT32,D);
    Tensor x(input),y(values),i(ids.buffer(),ACL_INT64,indices.shape()),out(indices);
    ACLNN_RUN(aclnnTopk,x,_k,-1,true,true,y,i);
    ACLNN_RUN(aclnnCast,i,ACL_INT32,out);
  }
  template<Device D,typename T>
  void Mean::compute(const StorageView& input,dim_t outer,dim_t axis_size,dim_t inner,bool sum,StorageView& output) const {
    StorageView fp32({outer,axis_size,inner},DataType::FLOAT32,D),result({outer,inner},DataType::FLOAT32,D);
    primitives<D>::convert(input.data<T>(),fp32.data<float>(),input.size());
    Tensor x(fp32),y(result);IntArray axes({1});
    ACLNN_RUN(aclnnReduceSum,x,axes,false,ACL_FLOAT,y);
    if(!sum) primitives<D>::mul(1.f/float(axis_size),result.data<float>(),result.data<float>(),result.size());
    primitives<D>::convert(result.data<float>(),output.data<T>(),output.size());
  }
  template<Device D,typename T>
  void Tile::compute(const StorageView& input,dim_t outer,dim_t inner,StorageView& output) const {
    Tensor x(input.buffer(),input.dtype(),{outer,1,inner}),y(output.buffer(),output.dtype(),{outer,_num_tiles,inner});
    IntArray repeats({1,_num_tiles,1});ACLNN_RUN(aclnnRepeat,x,repeats,y);
  }
  template<Device D,typename T>
  void Multinomial::compute(const StorageView& input,StorageView& output) const {
    StorageView ids({output.size()*2},DataType::INT32,D);
    Tensor x(input),i(ids.buffer(),ACL_INT64,output.shape()),y(output);
    const int64_t seed=get_random_generator()();
    ACLNN_RUN(aclnnMultinomial,x,_sample_size,true,seed,0,i);
    ACLNN_RUN(aclnnCast,i,ACL_INT32,y);
  }
  // Explicit rejections for functionality outside the initial Whisper FP16 path.
  // These must never silently read a device pointer on the host.
  template<Device D,typename T> void GumbelMax::add_gumbel_noise(const StorageView& input,StorageView& output) const {
    StorageView uniform(input.shape(),DataType::FLOAT32,D),scores(input.shape(),DataType::FLOAT32,D);
    Tensor u(uniform); const uint64_t seed=get_random_generator()();
    ACLNN_RUN(aclnnInplaceUniform,u,double(std::numeric_limits<float>::epsilon()),double(1),seed,0);
    primitives<D>::log(uniform.data<float>(),uniform.data<float>(),uniform.size());
    primitives<D>::mul(-1.f,uniform.data<float>(),uniform.data<float>(),uniform.size());
    primitives<D>::log(uniform.data<float>(),uniform.data<float>(),uniform.size());
    primitives<D>::convert(input.data<T>(),scores.data<float>(),input.size());
    primitives<D>::sub(scores.data<float>(),uniform.data<float>(),scores.data<float>(),input.size());
    primitives<D>::convert(scores.data<float>(),output.data<T>(),input.size());
  }
  template<Device D,typename T> void TopPMask::compute(const StorageView& input,const StorageView& probs,StorageView& output) const {
    const dim_t depth=input.dim(-1),rows=input.size()/depth;
    StorageView p(input.shape(),DataType::FLOAT32,D),sorted(input.shape(),DataType::FLOAT32,D);
    StorageView cumulative(input.shape(),DataType::FLOAT32,D),ids({input.size()*2},DataType::INT32,D);
    StorageView masked(input.shape(),input.dtype(),D),condition(input.shape(),DataType::INT8,D);
    primitives<D>::convert(probs.data<T>(),p.data<float>(),probs.size());
    Tensor x(p),v(sorted),indices(ids.buffer(),ACL_INT64,input.shape());
    ACLNN_RUN(aclnnSort,x,true,-1,true,v,indices);
    Tensor sums(cumulative); ACLNN_RUN(aclnnCumsum,v,-1,ACL_FLOAT,sums);
    primitives<D>::sub(cumulative.data<float>(),sorted.data<float>(),cumulative.data<float>(),input.size());
    Tensor mask(condition.buffer(),ACL_BOOL,input.shape());Scalar threshold(_p);
    ACLNN_RUN(aclnnGeScalar,sums,threshold,mask);
    Tensor scores(input.buffer(),input.dtype(),{rows,depth}),i(ids.buffer(),ACL_INT64,{rows,depth});
    Tensor picked(masked.buffer(),masked.dtype(),{rows,depth});
    ACLNN_RUN(aclnnGather,scores,1,i,picked);
    Tensor m(condition.buffer(),ACL_BOOL,{rows,depth}); Scalar fill(_mask_value);
    ACLNN_RUN(aclnnInplaceMaskedFillScalar,picked,m,fill);
    Tensor out(output.buffer(),output.dtype(),{rows,depth});
    ACLNN_RUN(aclnnInplaceScatter,out,1,i,picked,0);
  }
  template<> dim_t TopPMask::max_num_classes<Device::ASCEND>() { return std::numeric_limits<dim_t>::max(); }
  template<Device D,typename T> void MedianFilter::compute(const StorageView& input,dim_t depth,StorageView& output) const {
    if(_width < 1 || _width % 2 == 0 || depth<=_width/2) throw std::invalid_argument("MedianFilter width exceeds the reflectable input extent");
    const dim_t rows=input.size()/depth;
    std::vector<int32_t> indices(depth*_width);
    for(dim_t j=0;j<depth;++j) for(dim_t k=0;k<_width;++k) {
      dim_t read=std::abs(j+k-_width/2);
      if(read>=depth) read=2*depth-read-2;
      indices[j*_width+k]=int32_t(read);
    }
    StorageView ids({depth*_width},indices,D),windows({rows,depth*_width},input.dtype(),D);
    Tensor x(input.buffer(),input.dtype(),{rows,depth}),i(ids),w(windows);
    ACLNN_RUN(aclnnGatherV2,x,1,i,w);
    StorageView median_ids({rows*depth*2},DataType::INT32,D);
    Tensor window(windows.buffer(),windows.dtype(),{rows,depth,_width});
    Tensor values(output.buffer(),output.dtype(),{rows,depth}),mi(median_ids.buffer(),ACL_INT64,{rows,depth});
    ACLNN_RUN(aclnnMedianDim,window,-1,false,values,mi);
  }
  template<Device D,typename T> void RMSNorm::compute(const StorageView&,const StorageView&,StorageView&) const {
    throw std::invalid_argument("Ascend RMSNorm is outside the Whisper port");
  }
  template<Device D,typename T> void Rotary::compute(const StorageView&,const StorageView&,const StorageView&,StorageView&,bool) const {
    throw std::invalid_argument("Ascend Rotary is outside the Whisper port");
  }
  template<Device D,typename T> void AlibiAdd::compute(const StorageView&,const StorageView&,dim_t,StorageView&) const {
    throw std::invalid_argument("Ascend ALiBi is outside the Whisper port");
  }
  template<Device D,typename In,typename Out> void Quantize::quantize(const StorageView&,StorageView&,StorageView&) const {
    throw std::invalid_argument("Ascend quantization is not supported");
  }
  template<Device D,typename In,typename Out> void Dequantize::dequantize(const StorageView&,const StorageView&,StorageView&) const {
    throw std::invalid_argument("Ascend dequantization is not supported");
  }
  template<Device D,typename T> void Dequantize::dequantize_gemm_output(const StorageView&,const StorageView&,const StorageView&,bool,bool,const StorageView*,StorageView&) const {
    throw std::invalid_argument("Ascend quantized GEMM is not supported");
  }
  template<Device D,typename T> void ReduceAll::compute(const StorageView&,StorageView&) const {
    throw std::invalid_argument("Ascend tensor parallelism is not supported");
  }
  template<Device D,typename T> void GatherAll::compute(const StorageView&,StorageView&) const {
    throw std::invalid_argument("Ascend tensor parallelism is not supported");
  }
  template<> void FlashAttention::compute<Device::ASCEND>(StorageView&,StorageView&,StorageView&,StorageView&,
    StorageView*,StorageView*,StorageView*,bool,StorageView*,StorageView*,bool,StorageView*,dim_t) const {
    throw std::invalid_argument("Ascend fused attention is not enabled");
  }
  #undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                         \
    template void                                               \
    BiasAdd::compute<Device::ASCEND, T>(const StorageView& value,  \
                                     const StorageView& bias,   \
                                     StorageView& output,       \
                                     const StorageView* residual) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    SoftMax::compute<Device::ASCEND, T>(const StorageView& input,          \
                                     const StorageView* lengths,        \
                                     StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    LayerNorm::compute<Device::ASCEND, T>(const StorageView* beta,         \
                                       const StorageView* gamma,        \
                                       const StorageView& input,        \
                                       const dim_t axis,                \
                                       const dim_t outer_size,          \
                                       const dim_t axis_size,           \
                                       const dim_t inner_size,          \
                                       StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    Concat::compute<Device::ASCEND, T>(const std::vector<const StorageView*>& inputs, \
                                    StorageView& output) const;         \
    template void                                                       \
    Split::compute<Device::ASCEND, T>(const StorageView& input,            \
                                   std::vector<StorageView*>& outputs) const; \
    template void                                                       \
    Slide::compute<Device::ASCEND, T>(const StorageView& input,            \
                                   StorageView& output,                 \
                                   const dim_t& index) const;

    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                         \
    template void                                               \
    Gather::compute<Device::ASCEND, T>(const StorageView& data,    \
                                    const StorageView& input,   \
                                    const dim_t axis,           \
                                    const dim_t batch_dims,     \
                                    StorageView& output) const;

    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    TopK::compute<Device::ASCEND, T, int32_t>(const StorageView& x,        \
                                           StorageView& values,         \
                                           StorageView& indices) const;

    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                         \
    template void                                               \
    Mean::compute<Device::ASCEND, T>(const StorageView& input,     \
                                  const dim_t outer_size,       \
                                  const dim_t axis_size,        \
                                  const dim_t inner_size,       \
                                  const bool get_sum,           \
                                  StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                         \
    template void                                               \
    Tile::compute<Device::ASCEND, T>(const StorageView& input,     \
                                  const dim_t outer_size,       \
                                  const dim_t inner_size,       \
                                  StorageView& output) const;

    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    Multinomial::compute<Device::ASCEND, T>(const StorageView& input,      \
                                         StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    GumbelMax::add_gumbel_noise<Device::ASCEND, T>(const StorageView& x,   \
                                                StorageView& y) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void TopPMask::compute<Device::ASCEND, T>(const StorageView&, \
                                                    const StorageView&, \
                                                    StorageView&) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                             \
    template void                                                   \
    MedianFilter::compute<Device::ASCEND, T>(const StorageView& input, \
                                          const dim_t axis_size,    \
                                          StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void RMSNorm::compute<Device::ASCEND, T>(const StorageView&,  \
                                                   const StorageView&,  \
                                                   StorageView&) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
    template void                                                       \
    Rotary::compute<Device::ASCEND, T>(const StorageView&,                 \
                                    const StorageView&,                 \
                                    const StorageView&,                 \
                                    StorageView&,                       \
                                    bool) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                          \
    template void                                                \
    AlibiAdd::compute<Device::ASCEND, T>(const StorageView& input,  \
                                      const StorageView& alibi,  \
                                      const dim_t alibi_offset,  \
                                      StorageView& output) const;

    DECLARE_IMPL(float)
DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL
#define DECLARE_IMPL(T)                                                 \
        template void ReduceAll::compute<Device::ASCEND, T>(const StorageView&, \
                                                          StorageView&) const; \
        template void GatherAll::compute<Device::ASCEND, T>(const StorageView&, \
                                                          StorageView&) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)

#define CONV_IMPL(T) template void Conv1D::compute<Device::ASCEND,T>(const StorageView&,const StorageView&,const StorageView*,StorageView&,const StorageView*) const;
CONV_IMPL(float) CONV_IMPL(float16_t)
#define QUANT_IMPL(T) \
 template void Quantize::quantize<Device::ASCEND,T,int8_t>(const StorageView&,StorageView&,StorageView&) const; \
 template void Dequantize::dequantize<Device::ASCEND,int8_t,T>(const StorageView&,const StorageView&,StorageView&) const; \
 template void Dequantize::dequantize_gemm_output<Device::ASCEND,T>(const StorageView&,const StorageView&,const StorageView&,bool,bool,const StorageView*,StorageView&) const;
QUANT_IMPL(float) QUANT_IMPL(float16_t)

} }
