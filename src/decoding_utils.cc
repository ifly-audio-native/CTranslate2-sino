#include "ctranslate2/decoding_utils.h"

#include <numeric>
#include <set>

#include "ctranslate2/ops/ops.h"
#include "dispatch.h"
#ifdef CT2_WITH_ASCEND
#  include "ascend/tensor.h"
#  include <aclnnop/aclnn_scatter.h>
#endif

namespace ctranslate2 {

  DisableTokens::DisableTokens(StorageView& logits, const float disable_value)
    : _logits(logits)
    , _logits_data(logits.device() == Device::CPU ? logits.data<float>() : nullptr)
    , _disable_value(disable_value)
    , _batch_size(logits.dim(0))
    , _vocabulary_size(logits.dim(1))
  {
  }

  void DisableTokens::apply() {
    if (_ranges.empty())
      return;

    // Merge overlapping or adjacent ranges before building the scatter indices.
    std::sort(_ranges.begin(), _ranges.end());
    size_t num_ranges = 0;
    for (const auto& range : _ranges) {
      if (num_ranges && range.first <= _ranges[num_ranges - 1].second)
        _ranges[num_ranges - 1].second = std::max(_ranges[num_ranges - 1].second, range.second);
      else
        _ranges[num_ranges++] = range;
    }
    _ranges.resize(num_ranges);
#ifdef CT2_WITH_ASCEND
    // The caller already validated each interval. Avoid expanding long
    // intervals to one int32 index per disabled token, and avoid a scalar
    // maximum reduction followed by a device-to-host sync to get the extent.
    if (_logits.device() == Device::ASCEND && ascend::whisper_batch_enabled()
        && _logits.dtype() == DataType::FLOAT16 && _logits.rank() == 2
        && _logits.size() <= std::numeric_limits<int32_t>::max()) {
      const auto limit = _logits.size();
      _flat_indices.clear();
      for (const auto& r : _ranges) {
        if (r.first < 0 || r.second > limit || r.first >= r.second)
          throw std::invalid_argument("Invalid range of disabled tokens");
        if (r.second - r.first >= 1024) {
          primitives<Device::ASCEND>::fill(_logits.data<float16_t>() + r.first,
                                           float16_t(_disable_value), r.second - r.first);
        } else {
          for (auto j = r.first; j < r.second; ++j)
            _flat_indices.push_back(static_cast<int32_t>(j));
        }
      }
      if (!_flat_indices.empty()) {
        const dim_t n = _flat_indices.size();
        StorageView indices({n}, _flat_indices, Device::ASCEND);
        ascend::Tensor out(_logits.buffer(), DataType::FLOAT16, {limit});
        ascend::Tensor idx(indices);
        ascend::Scalar value{float16_t(_disable_value)};
        ACLNN_RUN(aclnnInplaceScatterValue, out, 0, idx, value, 0);
      }
      _ranges.clear();
      return;
    }
#endif


    dim_t num_indices = 0;
    for (const auto& range : _ranges)
      num_indices += range.second - range.first;
    _flat_indices.resize(num_indices);
    auto current = _flat_indices.begin();
    for (const auto& range : _ranges) {
      const auto end = current + (range.second - range.first);
      std::iota(current, end, range.first);
      current = end;
    }

    const Device device = _logits.device();
    const DataType dtype = _logits.dtype();
    const StorageView flat_indices({num_indices}, _flat_indices, device);

    DEVICE_AND_TYPE_DISPATCH(device, dtype,
                             primitives<D>::indexed_fill(_logits.data<T>(),
                                                         static_cast<T>(_disable_value),
                                                         flat_indices.data<int32_t>(),
                                                         num_indices));

    _ranges.clear();
  }


  RepetitionPenalty::RepetitionPenalty(const float penalty)
    : _penalty(penalty)
  {
  }

  void RepetitionPenalty::apply(dim_t,
                                StorageView& logits,
                                DisableTokens&,
                                const StorageView& sequences,
                                const std::vector<dim_t>&,
                                const std::vector<std::vector<size_t>>*) {
    if (!sequences)
      return;

    const Device device = logits.device();
    const DataType dtype = logits.dtype();

    StorageView previous_ids = sequences.to(device);
    StorageView previous_scores(device, dtype);
    ops::Gather(/*axis=*/-1, /*batch_dims=*/1)(logits, previous_ids, previous_scores);

    DEVICE_AND_TYPE_DISPATCH(device, dtype,
                             primitives<D>::penalize_previous_tokens(logits.data<T>(),
                                                                     previous_scores.data<T>(),
                                                                     previous_ids.data<int32_t>(),
                                                                     static_cast<T>(_penalty),
                                                                     logits.dim(0),
                                                                     previous_ids.dim(-1),
                                                                     logits.dim(-1)));
  }


  NoRepeatNgram::NoRepeatNgram(const size_t ngram_size)
    : _ngram_size(ngram_size)
  {
  }

  void NoRepeatNgram::apply(dim_t,
                            StorageView&,
                            DisableTokens& disable_tokens,
                            const StorageView& sequences,
                            const std::vector<dim_t>&,
                            const std::vector<std::vector<size_t>>*) {
    if (!sequences || sequences.dim(-1) < _ngram_size)
      return;

    const dim_t batch_size = sequences.dim(0);
    const dim_t length = sequences.dim(1);

    for (dim_t batch_id = 0; batch_id < batch_size; ++batch_id) {
      const auto* begin = sequences.index<int32_t>({batch_id, 0});
      const auto* end = begin + length;
      const auto* current_ngram_begin = end - _ngram_size + 1;

      std::set<size_t> ngram_final_tokens;

      while (true) {
        begin = std::search(begin, end, current_ngram_begin, end);
        if (begin + _ngram_size > end)
          break;
        ngram_final_tokens.emplace(begin[_ngram_size - 1]);
        begin += 1;
      }

      for (const auto token_id : ngram_final_tokens)
        disable_tokens.add(batch_id, token_id);
    }
  }


  SuppressSequences::SuppressSequences(std::vector<std::vector<size_t>> sequences) {
    for (auto& sequence : sequences) {
      if (sequence.empty())
        continue;
      if (sequence.size() == 1)  // Single tokens are always suppressed.
        _ids.emplace_back(sequence[0]);
      else
        _sequences.emplace_back(std::move(sequence));
    }
  }

  void SuppressSequences::apply(dim_t,
                                StorageView&,
                                DisableTokens& disable_tokens,
                                const StorageView& sequences,
                                const std::vector<dim_t>&,
                                const std::vector<std::vector<size_t>>*) {
    for (const auto token_id : _ids)
      disable_tokens.add(token_id);

    if (!sequences)
      return;

    const dim_t batch_size = sequences.dim(0);
    const dim_t length = sequences.dim(1);

    for (dim_t batch_id = 0; batch_id < batch_size; ++batch_id) {
      const auto* begin = sequences.index<int32_t>({batch_id, 0});
      const auto* end = begin + length;

      for (const auto& banned_sequence : _sequences) {
        const dim_t compare_length = banned_sequence.size() - 1;

        if (length < compare_length)
          continue;

        const bool disable_last = std::equal(end - compare_length,
                                             end,
                                             banned_sequence.begin(),
                                             banned_sequence.begin() + compare_length);

        if (disable_last)
          disable_tokens.add(batch_id, banned_sequence.back());
      }
    }
  }


  SuppressTokens::SuppressTokens(std::vector<size_t> ids)
    : _ids(std::move(ids))
  {
  }

  void SuppressTokens::apply(dim_t,
                             StorageView&,
                             DisableTokens& disable_tokens,
                             const StorageView&,
                             const std::vector<dim_t>&,
                             const std::vector<std::vector<size_t>>*) {
    for (const auto token_id : _ids)
      disable_tokens.add(token_id);
  }


  SuppressTokensBegin::SuppressTokensBegin(std::vector<size_t> ids)
    : _ids(std::move(ids))
  {
  }

  void SuppressTokensBegin::apply(dim_t step,
                                  StorageView& logits,
                                  DisableTokens& disable_tokens,
                                  const StorageView&,
                                  const std::vector<dim_t>& batch_offset,
                                  const std::vector<std::vector<size_t>>* prefix) {
    const dim_t batch_size = logits.dim(0);

    for (dim_t batch_id = 0; batch_id < batch_size; ++batch_id) {
      const dim_t sample_begin = get_sample_begin(batch_size, batch_id, batch_offset, prefix);

      if (step != sample_begin)
        continue;

      for (const auto token_id : _ids)
        disable_tokens.add(batch_id, token_id);
    }
  }

}
