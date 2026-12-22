// Copyright (c) 2023, Tri Dao.
// Splitting the different head dimensions to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "ctranslate2/ops/flash-attention/flash_fwd_launch_template.h"

#ifdef CT2_WITH_PPU
#include "whisper_batch.h"
#endif

template<>
void run_mha_fwd_<cutlass::half_t, 64>(Flash_fwd_params &params, cudaStream_t stream) {
#ifdef CT2_WITH_PPU
    // Keep the K/V tile and the order of the online softmax. Halve just the
    // query tile so fewer accumulators are live on each PPU thread.
    if (ctranslate2::whisper_batch::enabled()
        && params.b >= 16 && params.b <= 128 && params.h == 12 && params.h_k == 12
        && params.seqlen_q == 1500 && params.seqlen_k == 1500 && params.d == 64
        && !params.is_causal && !params.cu_seqlens_q && !params.cu_seqlens_k
        && !params.alibi_slopes_ptr && !params.p_ptr
        && params.window_size_left < 0 && params.window_size_right < 0) {
        using K = Flash_fwd_kernel_traits<64, 64, 128, 4, false, false, cutlass::half_t>;
        const dim3 grid((params.seqlen_q + K::kBlockM - 1) / K::kBlockM, params.b, params.h);
        flash_fwd_kernel<K, false, false, false, false, true, false>
          <<<grid, K::kNThreads, K::kSmemSize, stream>>>(params);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
#endif
    run_mha_fwd_hdim64<cutlass::half_t>(params, stream);
}
