// Standalone regression for the MLU Whisper decoder FA batch limit.
// Build with WITH_MLU_FUSED_ATTENTION=ON and expose one MLU.
#include "ctranslate2/ops/fused_attention.h"
#include "mlu/runtime.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace ctranslate2;

static void check_attention(dim_t length, bool expected) {
  // Only one row is still live, regardless of the initial batch size.
  const StorageView query({1, 12, 1, 64}, float16_t(0.f), Device::MLU);
  const StorageView key({1, 12, length, 64}, float16_t(0.f), Device::MLU);
  const StorageView value({1, 12, length, 64}, float16_t(0.f), Device::MLU);
  StorageView output(DataType::FLOAT16, Device::MLU);
  const bool fused = ops::FusedAttention()(query, key, value, nullptr, 0.125f, false, output);
  if (fused != expected || (fused && output.shape() != query.shape())
      || (!fused && !output.empty()))
    throw std::runtime_error("Unexpected MLU decoder FA dispatch");
}

int main() {
  setenv("CT2_MLU_COMPARE_CNNL_DECODER_FA", "1", 1);
  setenv("CT2_MLU_COMPARE_CNNL_CACHED_KV", "1", 1);
  setenv("CT2_MLU_COMPARE_CNNL_CACHED_CROSS_ONLY", "0", 1);
  if (get_device_count(Device::MLU) != 1)
    throw std::runtime_error("Expose a single MLU device for this test");
  set_device_index(Device::MLU, 0);
  for (dim_t length : {8, 1500}) {
    mlu::WhisperBatchScope small(true, 64);
    check_attention(length, true);
    for (bool active : {false, true}) {
      mlu::WhisperBatchScope large(active, 65);
      check_attention(length, false);
    }
    check_attention(length, true);
  }
  mlu::synchronize_device();
  std::cout << "PASS MLU decoder self/cross at B64, B65 and after shrink" << std::endl;
}
