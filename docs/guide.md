# Whisper user guide

[简体中文](guide_zh.md) · [README](../README_EN.md)

Use a [dependency image](../docker/README.md) to build from source or mount the release wheels for a single-device smoke test.

## 1. Select a backend

Run the commands in Bash from the repository root. Use Linux, CPython 3.10 and one visible device. Keep a separate environment per platform. The [installation table](installation.md) maps each wheel to its SDK and Python device. For NVIDIA follow the CUDA build below.

For a complete download of all 13 attachments from [v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0), use this PPU example. For a selective download follow the [two-wheel procedure](installation.md#2-verify-and-install). Replace the PPU filename with the exact filename for your platform. On DCU also retain the Hygon notice and export `CT2_CUDA_ALLOW_FP16=1`.

```bash
set -e
export PLATFORM=ppu
export DEVICE=cuda
export WHEELS="$HOME/ct2-wheels"
python3.10 -m venv .venv
. .venv/bin/activate
(
  cd "$WHEELS" || exit 1
  sha256sum -c SHA256SUMS
)
python -m pip install "$WHEELS/ctranslate2-4.9.3+ppu.1.0.0-cp310-cp310-linux_x86_64.whl" \
  "$WHEELS/faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl"
python -m pip check
```

Choose `PLATFORM` from `ppu`, `musa`, `mlu`, `npu`, `dcu` and `nvidia`. Set `DEVICE=mlu` for Cambricon, `DEVICE=ascend` for Ascend and `DEVICE=cuda` for the other four. The runner expects a single visible device at logical index 0.

### NVIDIA A800

This optional CUDA source build uses SM80 and CUDA 13.0. Start in a fresh shell with CMake, Ninja and the compiler from the [build prerequisites](build.md). The CUDA backend is built locally. The five vendor wheels target other platforms.

```bash
set -e
git submodule update --init --recursive
python3.10 -m venv .venv-cuda
. .venv-cuda/bin/activate
python -m pip install setuptools wheel pybind11==2.13.6
export CUDAToolkit_ROOT=/usr/local/cuda-13.0
export PATH="$CUDAToolkit_ROOT/bin:$PATH"
export CTRANSLATE2_ROOT="$PWD/install-cuda"
cmake -S . -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$CTRANSLATE2_ROOT" -DCMAKE_INSTALL_LIBDIR=lib \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DWITH_CUDA=ON -DWITH_CUDNN=OFF \
  -DWITH_MKL=OFF -DOPENMP_RUNTIME=COMP -DWITH_TENSOR_PARALLEL=OFF \
  -DWITH_FLASH_ATTN=ON -DBUILD_CLI=OFF -DBUILD_TESTS=OFF
cmake --build build-cuda --parallel 8
cmake --install build-cuda
export LD_LIBRARY_PATH="$CTRANSLATE2_ROOT/lib:$CUDAToolkit_ROOT/lib64:${LD_LIBRARY_PATH:-}"
unset CT2_LOCAL_VERSION
python -m pip install --no-build-isolation ./python
bash scripts/build/frontend.sh
python -m pip install ./faster-whisper/dist/faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl
export PLATFORM=nvidia DEVICE=cuda CUDA_VISIBLE_DEVICES=0
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite env
```

## 2. Prepare the model and recording

See [model preparation](models.md) for all seven checkpoints and input checks. If you already have converted local models, set `MODELS` and `JFK` to your own paths. Otherwise convert the tiny checkpoint in a conversion environment with the CT2 converter. The conversion dependencies can be kept separate from the device environment.

```bash
set -e
export MODELS="$HOME/models"
export JFK="$HOME/audio/jfk.flac"
mkdir -p "$MODELS" "$(dirname "$JFK")"
python -m pip install "transformers[torch]>=4.45,<5"
ct2-transformers-converter --model openai/whisper-tiny --revision 169d4a4341b33bc18d8881c4b69c2e104e1cc0af --output_dir "$MODELS/tiny" \
  --quantization float16 --copy_files tokenizer.json preprocessor_config.json
```

The exact JFK fixture comes from the pinned faster-whisper test suite. The URL and checksum also appear in [the fixture manifest](../scripts/build/assets.json). Copy the recording to the test machine before an offline run.

```bash
curl -fsSL https://raw.githubusercontent.com/SYSTRAN/faster-whisper/9fa78645d7913ff9d94d0907a2156526b19b4556/tests/data/jfk.flac -o "$JFK"
echo "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715  $JFK" | sha256sum -c -
```

On main, the [fixture tool](testing.md) can also fetch and verify JFK. Use these commands in place of the curl and checksum commands above.

```bash
python scripts/build/fetch_assets.py --group jfk
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
```

## 3. Transcribe

Return to the accelerator environment and set the same model and audio paths. Use any English audio file for normal transcription. The functional suites use the pinned JFK recording.

```bash
export MODELS="$HOME/models"
export JFK="${JFK:-$HOME/audio/jfk.flac}"
export MODEL="$MODELS/tiny"
export AUDIO="$JFK"
python scripts/transcribe.py --model "$MODEL" --audio "$AUDIO" --device "$DEVICE" \
  --compute-type float16 --language en --with-timestamps
```

Each line contains a segment start, end and text. Pass `--text-only` for joined text. The [Python example](../README_EN.md#python-api) exposes the individual segments. For PPU or MUSA use `--flash-attention` with the matching runtime. MLU and Ascend select the fused implementation with [environment variables](flash-attention.md). Hygon CT2 4.8.3 does not support FlashAttention.

## 4. Verify the installation

For smoke, place the converted tiny model under `$MODELS/tiny`. For integration, prepare the following seven directories with model.bin, tokenizer.json and the other conversion outputs.

```text
tiny/
tiny.en/
base.en/
small/
small.en/
distil-large-v3.5-ct2/
large-v3/
```

```bash
out="$(mktemp -d)"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite env --output "$out/env.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite smoke \
  --models "$MODELS" --audio "$JFK" --output "$out/smoke.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite integration \
  --models "$MODELS" --audio "$JFK" --output "$out/integration.json"
```

The JSON report records `status`, `suite`, `environment` and one row per model in `models`. A successful run returns zero. The tiny row checks the reference transcript. Each model must produce at least one segment, nonempty text, a valid time range and the requested precision on the selected device. Use a fresh output path per run.

[Fixtures, report format and sanitized example](testing.md)

## 5. Developer tests

The functional runner needs the installed pair and its dependencies. For native tests configure the selected backend with `BUILD_TESTS=ON` after restoring test fixtures. For Python development use a separate environment with pytest and the dependencies listed in [python/tests/requirements.txt](../python/tests/requirements.txt). Model conversion and some upstream tests may download files. For dataset evaluation follow [the reference procedure](../scripts/benchmark/README.md).

```bash
python -m pytest python/tests/test_storage_view.py -q
python -m pytest faster-whisper/tests/test_utils.py -k test_available_models -q
```
