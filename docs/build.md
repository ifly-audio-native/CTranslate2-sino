# Building from source

This guide builds the `ctranslate2-sino` backend library and packages the Python
wheel. Choose the CMake options and SDK for the target accelerator.

For NVIDIA A800 follow the [CUDA source build](guide.md#nvidia-a800). Hygon supplies its own backend (section 8).

See the [FlashAttention guide](flash-attention.md) for compile-time options, runtime switches and operator verification.

For an offline build from a read-only source mount, start with the [dependency image workflow](../docker/README.md#3-镜像内编译--build-from-source).

## 1. Prerequisites

- Linux; x86_64 for PPU, MUSA, MLU and DCU, aarch64 for NPU.
- CPython 3.10 with `pip`.
- CMake 3.24 or newer (the MUSA dependency image needed a newer CMake added
  explicitly), plus Ninja.
- A C++17 compiler (GCC was used for the validated builds).
- `git`, and network access to fetch the submodules.
- The vendor SDK for the target platform, including headers and libraries.
- `pybind11` (2.13.6 for PPU and MUSA, 3.0.0 for MLU, 3.0.2 for Ascend), `setuptools` and `wheel` to package the Python wheel.
- `patchelf` if you need to fix the extension RUNPATH after the fact.

## 2. Get the source

From an existing checkout, restore the seven recorded submodules before configuring CMake. For a new checkout of the [released version](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.1), run `git clone --branch v1.0.1 --recurse-submodules https://github.com/ifly-audio-native/CTranslate2-sino.git` and `cd CTranslate2-sino`. The additional fixture and report tools in the [testing guide](testing.md) are available on main.

```bash
git submodule update --init --recursive
git submodule status
```

An exported tree may lack gitlinks. In that case use the pinned URLs and commits in scripts/build/submodules.json with `python3 scripts/build/submodules.py`. Existing mismatched checkouts cause an error.

### Source archives without Git metadata

If Git transport is unavailable, use a fresh source export without .git. The following command verifies GitHub tarballs against scripts/build/archives.json and restores regular files for the seven top-level dependencies. Run it in a Linux directory with an empty third_party subdirectory for each dependency. Existing files in those subdirectories cause an error.

```bash
python3 scripts/build/restore_archives.py
# Offline alternative on another fresh export, using COMMIT.tar.gz files
# python3 scripts/build/restore_archives.py --cache /path/to/archive-cache
```

These archives contain the fixed top-level source files. They omit documentation symlinks and nested Git submodules. Use WITH_RUY=OFF for the four 4.9.3 builds here. To enable Ruy with its own dependencies, use the recursive Git checkout. GitHub can regenerate compressed archives. If a digest changes, verify the revision before updating the pin.

## 3. Choose the backend

Prepare a separate build directory for each backend. The following native build examples assume vendor SDKs, matching compilers and the stated development headers are already installed. Local paths are examples. A dependency image or vendor SDK is not distributed with the project. For PPU the packaged build uses `bash scripts/build/ppu.sh` with the PPU SDK under /usr/local/PPU_SDK. The explicit configuration below builds just the native library.

## 4. PPU

PPU reuses the SDK's CUDA-compatible runtime, so the build turns on the CUDA
backend with cuDNN and MKL, and builds FlashAttention 2 kernels from the bundled
CUTLASS submodule.

- Target architecture: SM 8.0. The validated build targets `CUDA_ARCH_LIST=8.0`,
  expressed to CMake as `-DCMAKE_CUDA_ARCHITECTURES=80`.
- `WITH_FLASH_ATTN=ON` builds the FA2 kernels; they need `third_party/cutlass`.
- `WITH_MKL=ON` with `OPENMP_RUNTIME=INTEL` matches the validated PPU build; MKL
  and Intel OpenMP must be present on the host.

```bash
export PPU_SDK_ROOT=/usr/local/PPU_SDK       # adjust to your SDK prefix
export MKL_ROOT=/opt/intel/mkl               # adjust to your MKL prefix

cmake -S . -B build-ppu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_CLI=OFF \
  -DBUILD_TESTS=OFF \
  -DWITH_CUDA=ON \
  -DWITH_CUDNN=ON \
  -DWITH_MKL=ON \
  -DOPENMP_RUNTIME=INTEL \
  -DWITH_FLASH_ATTN=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER="$PPU_SDK_ROOT/CUDA_SDK/bin/nvcc" \
  -DCUDAToolkit_ROOT="$PPU_SDK_ROOT/CUDA_SDK" \
  -DMKL_ROOT="$MKL_ROOT"

cmake --build build-ppu -j"$(nproc)"
cmake --install build-ppu --prefix "$PWD/install-ppu"
```

Notes:

- If MKL is not available, configure with `-DWITH_OPENBLAS=ON -DWITH_MKL=OFF` and
  `-DOPENMP_RUNTIME=COMP` instead; this changes the host math path and is not the
  configuration used for the published PPU measurements.

## 5. MUSA

MUSA kernels are under `src_musa/`. FlashAttention is delegated to the vendor
**MATE** runtime (encoder-side, FP16, through TVM-FFI), so the build needs both the
MUSA toolkit and the MATE TVM-FFI tree.

```bash
export MUSA_ROOT=/usr/local/musa              # adjust to your MUSA SDK prefix
export MATE_ROOT=/opt/mate                    # adjust to your MATE prefix
export MUSA_DEPS=/path/to/ct2-deps/native         # muThrust / muAlg headers
export MUSA_HOME="$MUSA_ROOT" CT2_NATIVE_ROOT="$MUSA_DEPS"
chmod +x scripts/build/mcc.sh

cmake -S . -B build-musa -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_CLI=OFF \
  -DBUILD_TESTS=OFF \
  -DWITH_MUSA=ON \
  -DMUSA_ARCH=31 -DMUSA_MCC_EXECUTABLE="$PWD/scripts/build/mcc.sh" \
  -DWITH_FLASH_ATTN=ON \
  -DMUSA_TOOLKIT_ROOT_DIR="$MUSA_ROOT" \
  -DMUSA_MATE_TVM_FFI_ROOT="$MATE_ROOT/tvm_ffi" \
  -DMUSA_THRUST_INCLUDE_DIR="$MUSA_DEPS/muthrust" \
  -DMUSA_CUB_INCLUDE_DIR="$MUSA_DEPS/mualg" \
  -DWITH_CUDA=OFF \
  -DWITH_CUDNN=OFF \
  -DWITH_MKL=OFF \
  -DWITH_OPENBLAS=ON \
  -DOPENMP_RUNTIME=COMP \
  -DOPENBLAS_INCLUDE_DIR=/usr/include/x86_64-linux-gnu/openblas-pthread/ \
  -DOPENBLAS_LIBRARY=/usr/lib/x86_64-linux-gnu/openblas-pthread/libopenblas.so

cmake --build build-musa -j"$(nproc)"
cmake --install build-musa --prefix "$PWD/install-musa"
```

Notes:

- `-DMUSA_ARCH=31` selects the MTT S5000 compute capability (`mp_31`).
- The provided `scripts/build/mcc.sh` wrapper sets the MUSA include paths and compiler options.
- MATE is a runtime dependency as well as a build input: at run time the model
  creation call with `flash_attention=True` loads the MATE TVM-FFI library and
  launcher. MATE is single-device per process and encoder-only; decoder attention
  stays on the ordinary MUSA path.

## 6. MLU

The MLU backend uses Cambricon **CNNL** and **CNNL Extra**. Fused attention is
compiled in with `WITH_MLU_FUSED_ATTENTION=ON`, but it is selected **at run time**
by environment variables, not by this flag alone. CPU-side matrix multiplication
can use static oneDNN (`WITH_DNNL=ON`).

```bash
export NEUWARE_HOME=/usr/local/neuware        # adjust to your Neuware prefix
export ONEDNN_ROOT=/opt/onednn               # static oneDNN tree

cmake -S . -B build-mlu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_CLI=OFF \
  -DBUILD_TESTS=OFF \
  -DWITH_MLU=ON -DWITH_MKL=OFF \
  -DWITH_MLU_FUSED_ATTENTION=ON \
  -DWITH_MLU_TRITON_BIAS_RESIDUAL=OFF \
  -DWITH_FLASH_ATTN=OFF \
  -DWITH_DNNL=ON \
  -DDNNL_INCLUDE_DIR="$ONEDNN_ROOT/include" \
  -DDNNL_LIBRARY="$ONEDNN_ROOT/lib/libdnnl.a" \
  -DWITH_OPENBLAS=ON \
  -DOPENMP_RUNTIME=COMP \
  -DENABLE_CPU_DISPATCH=ON \
  -DWITH_CUDA=OFF \
  -DWITH_CUDNN=OFF \
  -DWITH_MUSA=OFF \
  -DWITH_ASCEND=OFF \
  -DWITH_HIP=OFF \
  -DCMAKE_INSTALL_RPATH= \
  -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF

cmake --build build-mlu -j"$(nproc)"
cmake --install build-mlu --prefix "$PWD/install-mlu"
```

Notes:

- CNNL and CNNL Extra are resolved from the consolidated Neuware prefix
  (`$NEUWARE_HOME/include` for headers, `$NEUWARE_HOME/lib64` for libraries).
- `WITH_FLASH_ATTN=OFF` is intentional: it refers to the CUDA FA2 path. MLU fused
  attention is controlled by the MLU-specific flag above plus these runtime
  variables:

  ```bash
  export CT2_MLU_COMPARE_CNNL_ENCODER_FA=1
  export CT2_MLU_COMPARE_CNNL_DECODER_FA=1
  export CT2_MLU_COMPARE_CNNL_CACHED_KV=1
  ```

  The v1.0.1 wheel and source build use ordinary MLU attention for both decoder paths
  throughout each FP16 Whisper `generate` call that starts with more than 64
  prompts and `beam_size=1`. Encoder fusion stays eligible. Smaller calls can
  still use cached KV attention. For encoder-only operation at every batch
  size, set the last two variables to `0` before starting Python. With all
  three set to `0`, the backend uses ordinary MLU attention.
  See [MLU runtime settings](flash-attention.md) for the v1.0.0 wheel.
- The install RPATH is deliberately empty. The vendor libraries stay external and
  the extension gets `$ORIGIN` when the wheel is packaged (section 9).

## 7. NPU (Ascend)

The Ascend backend uses CANN 8.5.0 (OPP 8.5.0) on aarch64. CANN's fused attention
operators are part of the Ascend backend; `WITH_FLASH_ATTN=OFF` only disables the
CUDA FA2 path. Mode selection is a run-time decision via
`CT2_ASCEND_FUSED_ATTENTION`.

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh

export ASCEND_HOME=/usr/local/Ascend/cann-8.5.0
export ASCEND_DRIVER=/usr/local/Ascend/driver
export OPENBLAS_ROOT=/opt/openblas           # adjust to your OpenBLAS tree

cmake -S . -B build-ascend -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=ON \
  -DBUILD_CLI=OFF \
  -DBUILD_TESTS=OFF \
  -DWITH_ASCEND=ON \
  -DWITH_FLASH_ATTN=OFF \
  -DASCEND_ROOT="$ASCEND_HOME" \
  -DASCEND_INCLUDE_DIR="$ASCEND_HOME/include" \
  -DASCEND_ASCENDCL_LIBRARY="$ASCEND_HOME/lib64/libascendcl.so" \
  -DASCEND_OPAPI_LIBRARY="$ASCEND_HOME/lib64/libopapi.so" \
  -DASCEND_NNOPBASE_LIBRARY="$ASCEND_HOME/lib64/libnnopbase.so" \
  -DASCEND_HAL_LIBRARY="$ASCEND_DRIVER/lib64/driver/libascend_hal.so" \
  -DWITH_OPENBLAS=ON \
  -DOPENBLAS_INCLUDE_DIR="$OPENBLAS_ROOT/include" \
  -DOPENBLAS_LIBRARY="$OPENBLAS_ROOT/lib/libopenblas.a" \
  -DOPENMP_RUNTIME=COMP \
  -DWITH_CUDA=OFF \
  -DWITH_CUDNN=OFF \
  -DWITH_MKL=OFF \
  -DWITH_MLU=OFF \
  -DWITH_MUSA=OFF \
  -DWITH_HIP=OFF

cmake --build build-ascend -j"$(nproc)"
cmake --install build-ascend --prefix "$PWD/install-ascend"
```

Notes:

- Build on an aarch64 host (or with an aarch64 toolchain) so that the wheel gets
  the `linux_aarch64` platform tag; the release wheel is
  `cp310-cp310-linux_aarch64`.
- Enable BUILD_TESTS only after initializing the googletest submodule and restoring fixtures.
- Run-time FA modes:

  ```bash
  unset CT2_ASCEND_FUSED_ATTENTION           # default
  export CT2_ASCEND_FUSED_ATTENTION=encoder
  export CT2_ASCEND_FUSED_ATTENTION=all
  ```

  Other shapes, masks, layouts or dtypes use ordinary NPU attention.


## 8. DCU

The Hygon package uses a vendor CT2 4.8.3 native library and includes OpenBLAS. DTK HIP and driver libraries remain external.

## 9. Python packaging

The release scripts read the numeric project version from [VERSION](../VERSION). Run `python3 scripts/project_version.py --build` to check it before compiling. See [wheel versions](release.md) for the upstream versions and platform suffixes.

Run these commands from the repository root with CPython 3.10, setuptools, wheel, pybind11 and the matching platform toolchain. Choose only one backend. The PPU script builds its native library and applies the MKL preload and loader changes in a temporary staging tree. The other examples take the corresponding installation prefix from sections 5–7.

```bash
# PPU
bash scripts/build/ppu.sh
# MUSA
python3.10 scripts/build/backend.py musa install-musa
# MLU
python3.10 scripts/build/backend.py mlu install-mlu
# Ascend
python3.10 scripts/build/backend.py ascend install-ascend
```

The helper sets the platform local version (for example 4.9.3+musa.1.0.1), bundles the engine library, and inspects the extension's loader path with readelf. Verify local builds on the target device. The PPU script and frontend run with cached dependencies; MUSA, MLU and Ascend build with the vendor SDK images and cached build dependencies.

### Frontend

```bash
bash scripts/build/frontend.sh
```

This independent build runs python3 and setuptools in faster-whisper. Supply the upstream Silero VAD asset in faster-whisper/faster_whisper/assets or let the script fetch it at the pinned URL and verify SHA256. The packaged asset remains outside source control. Use an empty build directory. The shared wheel goes into faster-whisper/dist. The frontend distribution version is 1.2.1+sino.1.0.1. The build scripts run scripts/build/finalize_wheel.py to include notices and regenerate RECORD. The module version remains 1.2.1.

### Validate

Install the pair in a clean target environment, check the imported file locations, and run the encoder and speech examples in [installation](installation.md). Assert that libctranslate2.so.4 resolves inside the package, the selected accelerator is used and the transcript matches a known reference. For C++ tests [restore the upstream fixtures](testing.md) listed in scripts/build/assets.json and enable BUILD_TESTS. Build the ctranslate2_test target and run ctest --test-dir build-test --output-on-failure --no-tests=error with the actual build directory. Verify the input hashes before running the [benchmark](benchmark.md).
