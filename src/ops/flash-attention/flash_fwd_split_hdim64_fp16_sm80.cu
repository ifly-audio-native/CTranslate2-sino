// Copyright (c) 2023, Tri Dao.
// Splitting the different head dimensions to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "ctranslate2/ops/flash-attention/flash_fwd_launch_template.h"

#ifdef CT2_WITH_PPU
#include "whisper_batch.h"

template<>
void run_mha_fwd_splitkv_dispatch<cutlass::half_t, 64>(Flash_fwd_params& p, cudaStream_t stream) {
    // Whisper small appends one key/value per step. Only specialize the
    // non-split, unmasked case where a single query row is active.
    if (ctranslate2::whisper_batch::enabled()
        && p.num_splits <= 1 && p.d == 64 && p.h == 12 && p.h_k == 12
        && p.seqlen_q == 1 && p.seqlen_knew == 1 && p.b > 0 && p.b <= 128
        && p.knew_ptr && p.vnew_ptr && p.cu_seqlens_k && !p.cu_seqlens_q
        && !p.alibi_slopes_ptr && !p.p_ptr && !p.is_causal
        && p.window_size_left < 0 && p.window_size_right < 0) {
        using K = Flash_fwd_kernel_traits<64, 32, 128, 2, false, false, cutlass::half_t>;
        flash_fwd_splitkv_kernel<K, false, false, false, false, true, false, true>
          <<<dim3(1, p.b, p.h), K::kNThreads, K::kSmemSize, stream>>>(p);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    using Default = Flash_fwd_kernel_traits<64, 64, 256, 4, false, false, cutlass::half_t>;
    run_flash_splitkv_fwd<Default>(p, stream);
}
#else
template void run_mha_fwd_splitkv_dispatch<cutlass::half_t, 64>(Flash_fwd_params &params, cudaStream_t stream);

#endif
