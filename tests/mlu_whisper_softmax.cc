// Standalone device regression test for MLU Whisper two-token attention.
#include "ctranslate2/ops/softmax.h"
#include "mlu/runtime.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace ctranslate2;

static void compare(int rows, bool alternating, bool inplace, bool log) {
  std::vector<float> values(rows * 2);
  std::vector<int32_t> lengths(rows);
  for (int i = 0; i < rows; ++i) {
    values[2 * i] = float(i % 61 - 30) / 7.f;
    values[2 * i + 1] = float((i * 3) % 71 - 35) / 9.f;
    lengths[i] = 1 + i % 2;
  }
  if (!alternating)
    lengths[rows / 2] = 2 - (rows / 2) % 2;
  const StorageView mask({rows}, lengths, Device::MLU);
  auto run = [&](bool enabled) {
    auto scores = StorageView({rows, 2}, values).to(DataType::FLOAT16).to(Device::MLU);
    StorageView result(DataType::FLOAT16, Device::MLU);
    mlu::WhisperBatchScope scope(enabled);
    ops::SoftMax softmax(log);
    if (inplace)
      softmax(scores, mask, scores);
    else
      softmax(scores, mask, result);
    return (inplace ? scores : result).to_vector<float16_t>();
  };
  const auto reference = run(false);
  const auto actual = run(true);
  if (reference.size() != actual.size()
      || std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float16_t)) != 0)
    throw std::runtime_error("MLU masked softmax output mismatch");
  for (int row = 0; row < rows; ++row)
    if (lengths[row] == 1 && float(actual[row * 2 + 1]) != 0.f)
      throw std::runtime_error("Invalid masked suffix");
}

int main() {
  if (get_device_count(Device::MLU) != 1)
    throw std::runtime_error("Expose a single MLU device for this test");
  set_device_index(Device::MLU, 0);
  {
    mlu::WhisperBatchScope outer(true, 64);
    {
      mlu::WhisperBatchScope inner(false, 128);
      if (mlu::whisper_batch_active() || mlu::whisper_greedy_batch_size() != 128)
        return 1;
    }
    if (!mlu::whisper_batch_active() || mlu::whisper_greedy_batch_size() != 64)
      return 1;
    mlu::WhisperBatchScope encoder(true);
    if (mlu::whisper_greedy_batch_size() != 0)
      return 1;
  }
  if (mlu::whisper_batch_active() || mlu::whisper_greedy_batch_size() != 0)
    return 1;
  int cases = 0;
  for (int rows : {2, 23, 24, 25, 192, 384, 3072})
    for (bool alternating : {false, true})
      for (bool inplace : {false, true})
        for (bool log : {false, true}) {
          compare(rows, alternating, inplace, log);
          ++cases;
        }
  std::cout << "PASS " << cases << " cases plus nested scope restoration" << std::endl;
}
