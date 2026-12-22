#pragma once

namespace ctranslate2::mlu {
  // FP16 in-place bias plus residual for 5 contiguous rows of width 1280.
  bool try_triton_bias_residual(void* output, const void* bias, const void* residual);
}
