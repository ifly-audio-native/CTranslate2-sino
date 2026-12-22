# Supported platforms

These are the measured Linux configurations. The backend wheel targets CPython 3.10. Hardware access, driver and SDK installation are separate prerequisites.

| Platform | Accelerator | OS / CPU | Python | Driver | SDK |
| --- | --- | --- | --- | --- | --- |
| PPU | T-Head ZW810E | Ubuntu 22.04 / x86_64 | 3.10.13 | 1.4.1-816bc0 | PPU SDK 1.5.0-c4d23a |
| MUSA | MTT S5000 | Ubuntu 22.04.5 / x86_64 | 3.10.12 | 3.3.6-server | MUSA 4.3.6 |
| MLU | Cambricon MLU590-M9 | Ubuntu 22.04 / x86_64 | 3.10.12 | 6.2.11 | CNRT 7.5.0 / CNNL 2.2.1 |
| NPU | Ascend 910B3 | Ubuntu 22.04.5 / aarch64 | 3.10.12 | 26.0.rc1 | CANN 8.5.0 |
| DCU | Hygon BW1000 (gfx936) | Debian 12 / x86_64 | 3.10.16 | 6.3.16-V1.1.0a | DTK 26.04.rc4 |

## NVIDIA CUDA source configuration

NVIDIA A800 uses Linux x86_64, CPython 3.10.12, driver 580.65.06, CUDA 13.0 and SM80. Build CTranslate2 4.9.3 with [the CUDA instructions](guide.md#nvidia-a800) and select `device="cuda"`. The five distributed backend wheels are listed below.

## Runtime dependencies

See [dependency images](../docker/README.md) for public image references, SDK sources and single-device access.

- **PPU** — CUDA-compatible runtime 12.6.37, cuBLAS 12.6.0.22, cuDNN 8.9.5, MKL ILP64, Intel OpenMP.
- **MUSA** — muBLAS 1.10.6, OpenBLAS 0.3.20 pthread, GNU OpenMP, MATE 0.2.8.post2, TVM-FFI 0.1.11.post1+musa.1.
- **MLU** — CNDRV 3.5.3, CNNL Extra 2.3.1, OpenBLAS 0.3.20 OpenMP, GNU OpenMP, static oneDNN 3.1.1.
- **NPU** — AscendCL, ACLNN, OPP 8.5.0, OpenBLAS.
- **DCU** — HIP, HIPBLAS, HIPRAND, OpenMP, bundled OpenBLAS 0.3.20 pthread.

## Backend selection

| Platform | CT2 wheel | device |
| --- | --- | --- |
| PPU | `ctranslate2-4.9.3+ppu.1.0.1-cp310-cp310-linux_x86_64.whl` | `cuda` |
| MUSA | `ctranslate2-4.9.3+musa.1.0.1-cp310-cp310-linux_x86_64.whl` | `cuda` |
| MLU | `ctranslate2-4.9.3+mlu.1.0.1-cp310-cp310-linux_x86_64.whl` | `mlu` |
| NPU | `ctranslate2-4.9.3+ascend.1.0.1-cp310-cp310-linux_aarch64.whl` | `ascend` |
| DCU | `ctranslate2-4.8.3+hygon.1.0.0-cp310-cp310-linux_x86_64.whl` | `cuda` |

PPU uses a CUDA-compatible stack. The MUSA port uses muBLAS with the cuda device interface. MLU uses CNRT and CNNL. The Ascend port uses AscendCL and ACLNN. DCU uses a separate vendor 4.8.3 HIP build with bundled OpenBLAS; FlashAttention is not supported on DCU. The other four backends are 4.9.3. Select the wheel by its filename.

Use [installation](installation.md) and the [attention guide](flash-attention.md) together. The measured scope is single-device FP16 Whisper inference.
