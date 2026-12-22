// MLU operator implementations; unsupported optional features reject execution.
#include "ctranslate2/ops/ops.h"
#include "utils.h"
#include "mlu/runtime.h"
#include <limits>

#ifdef CT2_MLU_TRITON_BIAS_RESIDUAL
#include "triton_kernels.h"
#endif

namespace ctranslate2 {
  namespace ops {
    template <> dim_t TopPMask::max_num_classes<Device::MLU>() {
      throw std::runtime_error("MLU top-p sampling is not implemented");
    }
    template <Device D, typename T>
    void AlibiAdd::compute(const StorageView &input, const StorageView &alibi,
                           const dim_t alibi_offset, StorageView &output) const {
      throw std::runtime_error("MLU op not implemented: AlibiAdd::compute");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void AlibiAdd::compute<Device::MLU, T>(                                                 \
      const StorageView &input, const StorageView &alibi, const dim_t alibi_offset,                \
      StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void BiasAdd::compute(const StorageView &value, const StorageView &bias, StorageView &output,
                          const StorageView *residual) const {

#ifdef CT2_MLU_TRITON_BIAS_RESIDUAL
      if (residual && !_activation_type
          && (_axis == -1 || _axis == value.rank() - 1)
          && value.dtype() == DataType::FLOAT16
          && value.rank() && value.dim(-1) == 1280 && value.size() == 5 * 1280
          && output.buffer() == value.buffer()
          && bias.dtype() == value.dtype() && bias.device() == Device::MLU
          && bias.device_index() == value.device_index() && bias.size() == 1280
          && residual->dtype() == value.dtype() && residual->device() == Device::MLU
          && residual->device_index() == value.device_index() && residual->shape() == value.shape()
          && mlu::try_triton_bias_residual(output.buffer(), bias.buffer(), residual->buffer()))
        return;
#endif
      if (_axis == -1 || _axis == value.rank() - 1) {
        primitives<D>::add_batch_broadcast(bias.data<T>(), value.data<T>(), output.data<T>(),
                                           bias.size(), value.size());
      } else {
        const dim_t axis = _axis < 0 ? value.rank() + _axis : _axis;
        dim_t width = 1;
        for (dim_t i = axis + 1; i < value.rank(); ++i)
          width *= value.dim(i);

        primitives<D>::add_block_broadcast(bias.data<T>(), value.data<T>(), output.data<T>(), width,
                                           bias.size(), value.size());
      }
      if (residual)
        Add()(*residual, output, output);
      if (_activation_type)
        get_activation_op (*_activation_type)(output, output);
    }
#define DECLARE_IMPL(T)                                                                            \
  template void BiasAdd::compute<Device::MLU, T>(const StorageView &value,                         \
                                                 const StorageView &bias, StorageView &output,     \
                                                 const StorageView *residual) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Concat::compute(const std::vector<const StorageView *> &inputs,
                         StorageView &output) const {
      const dim_t axis = _axis < 0 ? output.rank() + _axis : _axis;
      dim_t outer = 1;
      for (dim_t i = 0; i < axis; ++i)
        outer *= output.dim(i);
      dim_t offset = 0;
      const dim_t step = output.dim(axis) * output.stride(axis);
      for (const auto *x : inputs) {
        const dim_t width = x->dim(axis) * x->stride(axis);
        if (!width)
          continue;
        mlu::copy_rows(mlu::dtype<T>(), outer, width, 0, step, x->buffer(),
                       output.data<T>() + offset);
        offset += width;
      }
    }
    template <Device D, typename T>
    void Split::compute(const StorageView &input, std::vector<StorageView *> &outputs) const {
      const dim_t axis = _axis < 0 ? input.rank() + _axis : _axis;
      dim_t outer = 1;
      for (dim_t i = 0; i < axis; ++i)
        outer *= input.dim(i);
      dim_t offset = 0;
      const dim_t step = input.dim(axis) * input.stride(axis);
      for (auto *x : outputs) {
        const dim_t width = x->dim(axis) * x->stride(axis);
        if (!width)
          continue;
        mlu::copy_rows(mlu::dtype<T>(), outer, width, step, 0, input.data<T>() + offset,
                       x->buffer());
        offset += width;
      }
    }
    template <Device D, typename T>
    void Slide::compute(const StorageView &input, StorageView &output, const dim_t &index) const {
      const dim_t axis = _axis < 0 ? input.rank() + _axis : _axis;
      dim_t outer = 1;
      for (dim_t i = 0; i < axis; ++i)
        outer *= input.dim(i);
      const dim_t width = output.dim(axis) * output.stride(axis);
      if (!width)
        return;
      const dim_t step = input.dim(axis) * input.stride(axis);
      mlu::copy_rows(mlu::dtype<T>(), outer, width, step, 0,
                     input.data<T>() + index * input.stride(axis), output.buffer());
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Concat::compute<Device::MLU, T>(const std::vector<const StorageView *> &inputs,    \
                                                StorageView &output) const;                        \
  template void Split::compute<Device::MLU, T>(const StorageView &input,                           \
                                               std::vector<StorageView *> &outputs) const;         \
  template void Slide::compute<Device::MLU, T>(const StorageView &input, StorageView &output,      \
                                               const dim_t &index) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Conv1D::compute(const StorageView &input, const StorageView &weight,
                         const StorageView *bias, StorageView &output,
                         const StorageView *qscale) const {
      if (qscale)
        throw std::invalid_argument("MLU Conv1D does not support quantization");
      const dim_t batch = input.dim(0), channels = input.dim(1), length = input.dim(2);
      const dim_t out_channels = weight.dim(0), kernel = weight.dim(2), out_length = output.dim(2);
      StorageView x({batch, length, channels}, input.dtype(), Device::MLU);
      StorageView w({out_channels, kernel, weight.dim(1)}, weight.dtype(), Device::MLU);
      StorageView y({batch, out_length, out_channels}, output.dtype(), Device::MLU);
      mlu::transpose(mlu::dtype<T>(), input.buffer(), x.buffer(), input.shape(), {0, 2, 1});
      mlu::transpose(mlu::dtype<T>(), weight.buffer(), w.buffer(), weight.shape(), {0, 2, 1});
      mlu::Tensor xd(mlu::dtype<T>(), {batch, 1, length, channels}),
          wd(mlu::dtype<T>(), {out_channels, 1, kernel, weight.dim(1)});
      mlu::Tensor yd(mlu::dtype<T>(), {batch, 1, out_length, out_channels}),
          bd(mlu::dtype<T>(), {out_channels});
      const int xs[] = {mlu::checked_dim(batch), 1, mlu::checked_dim(length),
                        mlu::checked_dim(channels)};
      const int ws[] = {mlu::checked_dim(out_channels), 1, mlu::checked_dim(kernel),
                        mlu::checked_dim(weight.dim(1))};
      const int ys[] = {mlu::checked_dim(batch), 1, mlu::checked_dim(out_length),
                        mlu::checked_dim(out_channels)};
      CNNL_CHECK(cnnlSetTensorDescriptor(xd, CNNL_LAYOUT_NHWC, mlu::dtype<T>(), 4, xs));
      CNNL_CHECK(cnnlSetTensorDescriptor(wd, CNNL_LAYOUT_NHWC, mlu::dtype<T>(), 4, ws));
      CNNL_CHECK(cnnlSetTensorDescriptor(yd, CNNL_LAYOUT_NHWC, mlu::dtype<T>(), 4, ys));
      cnnlConvolutionDescriptor_t desc;
      CNNL_CHECK(cnnlCreateConvolutionDescriptor(&desc));
      try {
        const int padding[] = {0, 0, int(_padding), int(_padding)}, stride[] = {1, int(_stride)},
                  dilation[] = {1, int(_dilation)};
        CNNL_CHECK(cnnlSetConvolutionDescriptor(desc, 4, padding, stride, dilation, _groups,
                                                CNNL_DTYPE_FLOAT));
        CNNL_CHECK(cnnlSetConvolutionDescriptorAllowTF32(desc, 0));
        float alpha = 1, beta_value = 0;
        int returned = 0;
        cnnlConvolutionFwdAlgoPerf_t perf;
        CNNL_CHECK(cnnlFindConvolutionForwardAlgo(
            mlu::handle(), desc, &alpha, xd, x.buffer(), wd, w.buffer(),
            bias ? (cnnlTensorDescriptor_t)bd : nullptr, bias ? bias->buffer() : nullptr,
            &beta_value, yd, y.buffer(), 1, &returned, &perf, nullptr, 0));
        if (returned != 1 || perf.status != CNNL_STATUS_SUCCESS)
          throw std::runtime_error("CNNL returned no convolution algorithm");
        size_t bytes = 0;
        CNNL_CHECK(cnnlGetConvolutionForwardWorkspaceSize(
            mlu::handle(), xd, wd, yd, bias ? (cnnlTensorDescriptor_t)bd : nullptr, desc, perf.algo,
            &bytes));
        mlu::Buffer workspace(bytes);
        CNNL_CHECK(cnnlConvolutionForward(
            mlu::handle(), desc, perf.algo, &alpha, xd, x.buffer(), wd, w.buffer(),
            bias ? (cnnlTensorDescriptor_t)bd : nullptr, bias ? bias->buffer() : nullptr,
            workspace.data(), bytes, &beta_value, yd, y.buffer()));
      } catch (...) {
        cnnlDestroyConvolutionDescriptor(desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyConvolutionDescriptor(desc));
      mlu::transpose(mlu::dtype<T>(), y.buffer(), output.buffer(), y.shape(), {0, 2, 1});
      if (_activation_type)
        get_activation_op (*_activation_type)(output, output);
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Conv1D::compute<Device::MLU, T>(                                                   \
      const StorageView &input, const StorageView &weight, const StorageView *bias,                \
      StorageView &output, const StorageView *qscale) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename InT, typename OutT>
    void Dequantize::dequantize(const StorageView &input, const StorageView &scale,
                                StorageView &output) const {
      throw std::runtime_error("MLU op not implemented: Dequantize::dequantize");
    }
    template <Device D, typename T>
    void Dequantize::dequantize_gemm_output(const StorageView &c, const StorageView &a_scale,
                                            const StorageView &b_scale, const bool transpose_a,
                                            const bool transpose_b, const StorageView *bias,
                                            StorageView &y) const {
      throw std::runtime_error("MLU op not implemented: Dequantize::dequantize_gemm_output");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Dequantize::dequantize<Device::MLU, int8_t, T>(                                    \
      const StorageView &, const StorageView &, StorageView &) const;                              \
  template void Dequantize::dequantize_gemm_output<Device::MLU, T>(                                \
      const StorageView &, const StorageView &, const StorageView &, const bool, const bool,       \
      const StorageView *, StorageView &) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Gather::compute(const StorageView &data, const StorageView &input, const dim_t axis,
                         const dim_t batch_dims, StorageView &output) const {
      if (!output.size())
        return;
      if (axis != batch_dims)
        throw std::invalid_argument("MLU Gather requires axis == batch_dims");
      const dim_t inner = data.stride(axis), width = data.dim(axis);
      const dim_t batches = data.size() / (width * inner), ids = input.size() / batches;
      mlu::Tensor source(mlu::dtype<T>(), {batches, width, inner});
      mlu::Tensor indices(CNNL_DTYPE_INT32, {batches, ids});
      mlu::Tensor target(mlu::dtype<T>(), {batches, ids, inner});
      CNNL_CHECK(cnnlBatchGatherV2_v2(mlu::handle(), 1, 1, 0, source, data.buffer(), indices,
                                      input.buffer(), target, output.buffer()));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Gather::compute<Device::MLU, T>(const StorageView &data, const StorageView &input, \
                                                const dim_t axis, const dim_t batch_dims,          \
                                                StorageView &output) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void GumbelMax::add_gumbel_noise(const StorageView &x, StorageView &y) const {
      StorageView uniform(x.shape(), DataType::FLOAT32, Device::MLU);
      mlu::Tensor desc(uniform);
      const auto sequence = mlu::next_random_sequence(x.size());
      CNNL_CHECK(cnnlGenerateRandUniform(
          mlu::handle(), CNNL_RAND_RNG_PHILOX, false, sequence.first, sequence.second, nullptr,
          nullptr, 0, std::numeric_limits<float>::min(), 1, desc, uniform.buffer()));
      // Match the vendored CPU/CUDA implementation: x + (-log(U)).
      primitives<Device::MLU>::log(uniform.data<float>(), uniform.data<float>(), uniform.size());
      primitives<Device::MLU>::mul(-1.f, uniform.data<float>(), uniform.data<float>(),
                                   uniform.size());
      StorageView values = x.to(DataType::FLOAT32);
      primitives<Device::MLU>::add(values.data<float>(), uniform.data<float>(),
                                   uniform.data<float>(), uniform.size());
      y.copy_from(uniform.to(x.dtype()));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void GumbelMax::add_gumbel_noise<Device::MLU, T>(const StorageView &x, StorageView &y)  \
      const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void LayerNorm::compute(const StorageView *beta, const StorageView *gamma,
                            const StorageView &input, const dim_t axis, const dim_t outer_size,
                            const dim_t axis_size, const dim_t inner_size,
                            StorageView &output) const {
      if (inner_size != 1) {
        StorageView transposed({outer_size, inner_size, axis_size}, input.dtype(), Device::MLU);
        StorageView normalized(transposed.shape(), input.dtype(), Device::MLU);
        mlu::transpose(mlu::dtype<T>(), input.buffer(), transposed.buffer(),
                       {outer_size, axis_size, inner_size}, {0, 2, 1});
        compute<D, T>(beta, gamma, transposed, 2, outer_size * inner_size, axis_size, 1,
                      normalized);
        mlu::transpose(mlu::dtype<T>(), normalized.buffer(), output.buffer(), normalized.shape(),
                       {0, 2, 1});
        return;
      }
      (void)axis;
      mlu::Tensor x(mlu::dtype<T>(), {outer_size, axis_size}),
          weights(mlu::dtype<T>(), {axis_size});
      mlu::Tensor stats(CNNL_DTYPE_FLOAT, {outer_size});
      cnnlNormDescriptor_t desc;
      CNNL_CHECK(cnnlCreateNormDesc(&desc));
      try {
        bool reduced = false;
        CNNL_CHECK(cnnlSetNormDescAttr(desc, CNNL_NORM_DESC_ALLOW_REDUCED_PRECISION, &reduced,
                                       sizeof(reduced)));
        size_t bytes = 0;
        CNNL_CHECK(cnnlGetLayerNormOpWorkspaceSize(mlu::handle(), 1, x, &bytes));
        mlu::Buffer workspace(bytes), mean(outer_size * sizeof(float)),
            rstd(outer_size * sizeof(float));
        CNNL_CHECK(cnnlLayerNormForward_v2(
            mlu::handle(), desc, x, input.buffer(), 1, weights, gamma ? gamma->buffer() : nullptr,
            beta ? beta->buffer() : nullptr, _epsilon, workspace.data(), bytes, x, output.buffer(),
            stats, mean.data(), rstd.data()));
      } catch (...) {
        cnnlDestroyNormDesc(desc);
        throw;
      }
      CNNL_CHECK(cnnlDestroyNormDesc(desc));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void LayerNorm::compute<Device::MLU, T>(                                                \
      const StorageView *beta, const StorageView *gamma, const StorageView &input,                 \
      const dim_t axis, const dim_t outer_size, const dim_t axis_size, const dim_t inner_size,     \
      StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Mean::compute(const StorageView &input, const dim_t outer_size, const dim_t axis_size,
                       const dim_t inner_size, const bool get_sum, StorageView &output) const {
      mlu::reduce(mlu::dtype<T>(), input.buffer(), {outer_size, axis_size, inner_size},
                  output.buffer(), {outer_size, 1, inner_size}, {1},
                  get_sum ? CNNL_REDUCE_ADD : CNNL_REDUCE_AVG);
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Mean::compute<Device::MLU, T>(const StorageView &input, const dim_t outer_size,    \
                                              const dim_t axis_size, const dim_t inner_size,       \
                                              const bool get_sum, StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void MedianFilter::compute(const StorageView &input, const dim_t axis_size,
                               StorageView &output) const {
      const dim_t depth = axis_size, rows = input.size() / depth, rank = _width / 2;
      if (_width <= 1 || depth <= rank) {
        output.copy_from(input);
        return;
      }
      if ((_width % 2) == 0 || _width > 129)
        throw std::invalid_argument("MLU median filter requires odd width <=129");
      std::vector<int32_t> host_indices(depth * _width);
      for (dim_t col = 0; col < depth; ++col)
        for (dim_t k = -rank; k <= rank; ++k) {
          dim_t index = col + k;
          if (index < 0)
            index = -index;
          if (index >= depth)
            index = 2 * depth - index - 2;
          host_indices[col * _width + k + rank] = index;
        }
      StorageView indices({1, depth * _width}, host_indices, Device::MLU);
      Tile(0, rows)(indices);
      StorageView source(input.dtype(), Device::MLU);
      source.view(const_cast<void *>(input.buffer()), {rows, depth});
      StorageView windows(input.dtype(), Device::MLU);
      Gather(1, 1)(source, indices, windows);
      windows.reshape({rows * depth, _width});
      const dim_t count = rank + 1;
      StorageView selected({rows * depth, count}, input.dtype(), Device::MLU);
      StorageView positions({rows * depth, count}, DataType::INT32, Device::MLU);
      mlu::Tensor wd(windows), vd(selected), id(positions);
      size_t bytes = 0;
      CNNL_CHECK(
          cnnlGetTopKTensorWorkspaceSize(mlu::handle(), wd, count, 1, false, vd, id, &bytes));
      mlu::Buffer workspace(bytes);
      CNNL_CHECK(cnnlTopKTensor_v3(mlu::handle(), wd, windows.buffer(), count, 1, false, true, true,
                                   workspace.data(), bytes, vd, selected.buffer(), id,
                                   positions.buffer()));
      mlu::Tensor median(mlu::dtype<T>(), {rows * depth, 1}, {count, 1}),
          target(mlu::dtype<T>(), {rows * depth, 1});
      mlu::copy_tensor(median, selected.data<T>() + rank, target, output.buffer());
    }
#define DECLARE_IMPL(T)                                                                            \
  template void MedianFilter::compute<Device::MLU, T>(                                             \
      const StorageView &input, const dim_t axis_size, StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Multinomial::compute(const StorageView &input, StorageView &output) const {
      const dim_t depth = input.dim(-1), rows = input.size() / depth;
      mlu::Tensor source(mlu::dtype<T>(), {rows, depth}),
          target(CNNL_DTYPE_INT32, {rows, _sample_size});
      size_t bytes = 0;
      CNNL_CHECK(cnnlGetRandGenerateMultinomialWorkspaceSize_v2(mlu::handle(), source, target,
                                                                false, &bytes));
      mlu::Buffer workspace(bytes);
      const auto sequence = mlu::next_random_sequence(input.size() + output.size());
      CNNL_CHECK(cnnlGenerateRandMultinomial_v2(
          mlu::handle(), CNNL_RAND_RNG_PHILOX, CNNL_COMPUTATION_HIGH_PRECISION, source,
          input.buffer(), false, sequence.first, sequence.second, nullptr, nullptr, 0, true, false,
          false, workspace.data(), bytes, target, output.buffer()));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Multinomial::compute<Device::MLU, T>(const StorageView &input,                     \
                                                     StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void ReduceAll::compute(const StorageView &input, StorageView &output) const {
      if (ScopedMPISetter::getNRanks() != 1)
        throw std::runtime_error("MLU collective execution is not implemented");
      output.copy_from(input);
    }
    template <Device D, typename T>
    void GatherAll::compute(const StorageView &input, StorageView &output) const {
      if (ScopedMPISetter::getNRanks() != 1)
        throw std::runtime_error("MLU collective execution is not implemented");
      output.copy_from(input);
    }
#define DECLARE_IMPL(T)                                                                            \
  template void GatherAll::compute<Device::MLU, T>(const StorageView &, StorageView &) const;      \
  template void ReduceAll::compute<Device::MLU, T>(const StorageView &, StorageView &) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL

    template <Device D, typename InT, typename OutT>
    void Quantize::quantize(const StorageView &input, StorageView &output,
                            StorageView &scale) const {
      throw std::runtime_error("MLU op not implemented: Quantize::quantize");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Quantize::quantize<Device::MLU, T, int8_t>(const StorageView &, StorageView &,     \
                                                           StorageView &) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void RMSNorm::compute(const StorageView &gamma, const StorageView &input,
                          StorageView &output) const {
      throw std::runtime_error("MLU op not implemented: RMSNorm::compute");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void RMSNorm::compute<Device::MLU, T>(const StorageView &, const StorageView &,         \
                                                 StorageView &) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Rotary::compute(const StorageView &input, const StorageView &sin, const StorageView &cos,
                         StorageView &output, bool is_transposed) const {
      throw std::runtime_error("MLU op not implemented: Rotary::compute");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Rotary::compute<Device::MLU, T>(const StorageView &, const StorageView &,          \
                                                const StorageView &, StorageView &, bool) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void SoftMax::compute(const StorageView &input, const StorageView *lengths,
                          StorageView &output) const {
      const dim_t depth = input.dim(-1), rows = input.size() / depth;
      const float alpha = 1, beta = 0;
      const auto algorithm = _log ? CNNL_SOFTMAX_LOG : CNNL_SOFTMAX_ACCURATE;
      auto execute = [&](dim_t first, dim_t count, dim_t width) {
        if (!width)
          return;
        mlu::Tensor desc(mlu::dtype<T>(), {count, 1, width}, {depth, depth, 1});
        if (width == depth) {
          CNNL_CHECK(cnnlSoftmaxForward(mlu::handle(), algorithm, CNNL_SOFTMAX_MODE_LOW_DIMENSION,
                                        &alpha, desc, input.data<T>() + first * depth, &beta, desc,
                                        output.data<T>() + first * depth));
        } else {
          // CNNL softmax requires contiguous tensors. Compact valid prefixes
          // with a device copy and scatter them back without CPU arithmetic.
          mlu::Tensor dense(mlu::dtype<T>(), {count, 1, width});
          mlu::Buffer packed(count * width * sizeof(T)), result(count * width * sizeof(T));
          mlu::copy_tensor(desc, input.data<T>() + first * depth, dense, packed.data());
          CNNL_CHECK(cnnlSoftmaxForward(mlu::handle(), algorithm, CNNL_SOFTMAX_MODE_LOW_DIMENSION,
                                        &alpha, dense, packed.data(), &beta, dense, result.data()));
          mlu::copy_tensor(dense, result.data(), desc, output.data<T>() + first * depth);
        }
      };
      if (!lengths) {
        execute(0, rows, depth);
        return;
      }
      const auto lens = lengths->to_vector<int32_t>();
      // A two-token causal prompt has alternating valid widths 1 and 2.
      // Compact the even and odd rows in separate batches. Use the same
      // CNNL softmax for both widths and explicitly clear the masked column.
      if (!_log && depth == 2 && rows >= 24 && rows % 2 == 0
          && input.dtype() == DataType::FLOAT16 && mlu::whisper_batch_active()) {
        bool alternating = true;
        for (dim_t i = 0; i < rows; ++i) {
          if (lens[i] != 1 + (i & 1)) {
            alternating = false;
            break;
          }
        }
        if (alternating) {
          const auto type = mlu::dtype<T>();
          const dim_t count = rows / 2;
          mlu::Buffer src(2 * count * sizeof(T)), dst(2 * count * sizeof(T));
          for (dim_t i = 0; i < 2; ++i) {
            const dim_t width = i + 1;
            mlu::Tensor desc(type, {count, 1, width});
            mlu::copy_rows(type, count, width, 4, width, input.data<T>() + i * 2, src.data());
            CNNL_CHECK(cnnlSoftmaxForward(mlu::handle(), algorithm, CNNL_SOFTMAX_MODE_LOW_DIMENSION,
                                          &alpha, desc, src.data(), &beta, desc, dst.data()));
            mlu::copy_rows(type, count, width, width, 4, dst.data(), output.data<T>() + i * 2);
          }
          const T zero = T(0);
          mlu::fill(type, output.data<T>() + 1, &zero, count, 4);
          return;
        }
      }
      for (dim_t row = 0; row < rows;) {
        const dim_t width = std::max<dim_t>(0, std::min<dim_t>(depth, lens[row]));
        dim_t end = row + 1;
        while (end < rows && lens[end] == lens[row])
          ++end;
        execute(row, end - row, width);
        // CT2 defines masked suffixes as zero for both softmax and log-softmax.
        const T tail = T(0);
        if (width < depth)
          for (dim_t i = row; i < end; ++i)
            mlu::fill(mlu::dtype<T>(), output.data<T>() + i * depth + width, &tail, depth - width);
        row = end;
      }
    }
#define DECLARE_IMPL(T)                                                                            \
  template void SoftMax::compute<Device::MLU, T>(                                                  \
      const StorageView &input, const StorageView *lengths, StorageView &output) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void Tile::compute(const StorageView &input, const dim_t outer_size, const dim_t inner_size,
                       StorageView &output) const {
      if (!input.size() || !_num_tiles)
        return;
      mlu::Tensor from(mlu::dtype<T>(), {outer_size, 1, inner_size});
      mlu::Tensor to(mlu::dtype<T>(), {outer_size, _num_tiles, inner_size});
      CNNL_CHECK(cnnlTile(mlu::handle(), from, input.buffer(), to, output.buffer()));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void Tile::compute<Device::MLU, T>(const StorageView &input, const dim_t outer_size,    \
                                              const dim_t inner_size, StorageView &output) const;
    DECLARE_ALL_TYPES(DECLARE_IMPL)
#undef DECLARE_IMPL

    template <Device D, typename DataType, typename IndexType>
    void TopK::compute(const StorageView &x, StorageView &values, StorageView &indices) const {
      const dim_t depth = x.dim(-1), rows = x.size() / depth;
      mlu::Tensor input(mlu::dtype<DataType>(), {rows, depth}),
          out(mlu::dtype<DataType>(), {rows, _k});
      mlu::Tensor ids(CNNL_DTYPE_INT32, {rows, _k});
      size_t bytes = 0;
      CNNL_CHECK(
          cnnlGetTopKTensorWorkspaceSize(mlu::handle(), input, _k, 1, true, out, ids, &bytes));
      mlu::Buffer workspace(bytes);
      CNNL_CHECK(cnnlTopKTensor_v3(mlu::handle(), input, x.buffer(), _k, 1, true, true, true,
                                   workspace.data(), bytes, out, values.buffer(), ids,
                                   indices.buffer()));
    }
#define DECLARE_IMPL(T)                                                                            \
  template void TopK::compute<Device::MLU, T, int32_t>(const StorageView &x, StorageView &values,  \
                                                       StorageView &indices) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <Device D, typename T>
    void TopPMask::compute(const StorageView &input, const StorageView &probs,
                           StorageView &output) const {
      throw std::runtime_error("MLU op not implemented: TopPMask::compute");
    }
#define DECLARE_IMPL(T)                                                                            \
  template void TopPMask::compute<Device::MLU, T>(const StorageView &, const StorageView &,        \
                                                  StorageView &) const;
    DECLARE_IMPL(float)
    DECLARE_IMPL(float16_t)
#undef DECLARE_IMPL

    template <>
    void FlashAttention::compute<Device::MLU>(StorageView &, StorageView &, StorageView &,
                                              StorageView &, StorageView *, StorageView *,
                                              StorageView *, bool, StorageView *, StorageView *,
                                              const bool, StorageView *, dim_t) const {
      throw std::runtime_error("FlashAttention do not support for MLU");
    }
  } // namespace ops
} // namespace ctranslate2
