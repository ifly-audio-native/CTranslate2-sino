# ctranslate2-sino

[简体中文](README_zh.md) · [User guide](docs/guide.md) · [Installation](docs/installation.md) · [Build](docs/build.md) · [FlashAttention](docs/flash-attention.md)

Run Whisper transcription on six accelerator platforms using one Python API. This repository integrates [CTranslate2 4.9.3](https://github.com/OpenNMT/CTranslate2) with [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper). Version 1.0.0 provides one shared frontend wheel and five backend wheels. NVIDIA A800 uses a CUDA source build. Hygon BW1000 uses the vendor's CT2 4.8.3 backend.

## Porting and validation team

The iFLYTEK Audio Project Team (科大讯飞音频项目组) maintains the platform integrations and validates them on hardware. SYSTRAN, OpenNMT, Moore Threads and their respective contributors retain their copyright. See [upstream projects and licenses](#upstream-projects-and-licenses).

## Compatibility changes

- Applications keep the `ctranslate2` and `faster_whisper` imports, the CT2 model format and a common `WhisperModel` interface.
- T-Head uses a CUDA-compatible runtime. Moore Threads uses muBLAS and MATE. Cambricon uses CNNL and tiled FP16 Dense operations. Ascend uses AscendCL and ACLNN. Hygon provides its HIP backend.
- The shared frontend keeps the end-of-text token available during automatic suppression and provides audio decoding, transcription and segment timestamps.

## Supported platforms

Use `--platform` to select a test environment and `device` for the Python API and CLI. Several backends expose `cuda`. Choose the wheel by platform and install only one backend per environment.

| Platform and device | --platform | device | CT2 version and distribution | Attention |
|---|---|---|---|---|
| T-Head ZW810E | `ppu` | `cuda` | 4.9.3+ppu.1.0.0 (wheel) | FA2 |
| MTT S5000 | `musa` | `cuda` | 4.9.3+musa.1.0.0 (wheel) | MATE |
| Cambricon MLU590-M9 | `mlu` | `mlu` | 4.9.3+mlu.1.0.0 (wheel) | CNNL |
| Ascend 910B3 | `npu` | `ascend` | 4.9.3+ascend.1.0.0 (wheel) | CANN |
| Hygon BW1000 | `dcu` | `cuda` | 4.8.3+hygon.1.0.0 (wheel) | Standard attention, no FA |
| NVIDIA A800 | `nvidia` | `cuda` | 4.9.3 (source build) | FA2 |

See the [wheel filenames](docs/installation.md) and the [NVIDIA source build](docs/guide.md#nvidia-a800). The Hygon vendor backend does not support FlashAttention. Set `CT2_CUDA_ALLOW_FP16=1` for FP16 on DCU.

### Cambricon MLU590

Use `device="mlu"` and `compute_type="float16"` on MLU590-M9. For CNNL fused attention, keep `flash_attention=False` in Python and set the [backend flags](docs/flash-attention.md) before starting the process. Ascend also selects fused attention through its backend.

## Installation

Prepare the Linux driver and SDK for your accelerator. This example installs the PPU pair from the repository root. Place both wheels and `SHA256SUMS` in `$HOME/ct2-wheels` and expose one accelerator. For another backend, adjust the filename, `PLATFORM` and `DEVICE` together.

```bash
set -e
export PLATFORM=ppu
export DEVICE=cuda
export WHEELS="$HOME/ct2-wheels"
export MODEL="$HOME/models/tiny"
export AUDIO="$HOME/audio/example.wav"
python3.10 -m venv .venv
. .venv/bin/activate
BACKEND=ctranslate2-4.9.3+ppu.1.0.0-cp310-cp310-linux_x86_64.whl
FRONTEND=faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl
(
  cd "$WHEELS" || exit 1
  set -- "$BACKEND" "$FRONTEND"
  case "$BACKEND" in
    *+hygon.*) set -- "$@" "ctranslate2-4.8.3+hygon.1.0.0-LICENSE-NOTICE.md" ;;
  esac
  for f in "$@"; do
    awk -v f="$f" '$2==f {print}' SHA256SUMS | sha256sum -c - || exit 1
  done
)
python -m pip install "$WHEELS/$BACKEND" "$WHEELS/$FRONTEND"
python -m pip check
if [ "$PLATFORM" = dcu ]; then export CT2_CUDA_ALLOW_FP16=1; fi
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite env
```

To build from source, run `git submodule update --init --recursive` and follow the [backend guide](docs/build.md). Run `bash scripts/build/frontend.sh` for the shared frontend. The [user guide](docs/guide.md) covers optional test dependencies and model conversion.

## Usage

Set `MODEL` to a local CT2 model directory containing `model.bin` and `tokenizer.json`. Set `AUDIO` to an English recording. The examples use logical device 0.

### Python API

```python
import os
from faster_whisper import WhisperModel

model = WhisperModel(
    os.environ["MODEL"], device=os.environ["DEVICE"], device_index=0,
    compute_type="float16", flash_attention=False, local_files_only=True,
    cpu_threads=1, num_workers=1,
)
segments, info = model.transcribe(
    os.environ["AUDIO"], language="en", beam_size=1, temperature=0.0,
    vad_filter=False, condition_on_previous_text=False,
)
for segment in segments:
    print(f"[{segment.start:.2f} – {segment.end:.2f}] {segment.text.strip()}")
```

### Command line

```bash
python scripts/transcribe.py --model "$MODEL" --audio "$AUDIO" \
  --device "$DEVICE" --language en --with-timestamps
```

The CLI writes the transcript to standard output. Use `--text-only` for the combined text.

## Test images and environments

The table records the combinations used on hardware. Use the matching vendor SDK image or an equivalent environment. See the [container guide](docker/README.md) for dependencies, device access and offline builds.

| Platform and device | Architecture | Python | Driver | SDK or operator library |
|---|---|---|---|---|
| T-Head ZW810E | amd64 | 3.10.13 | 1.4.1-816bc0 | PPU SDK 1.5.0-c4d23a |
| MTT S5000 | amd64 | 3.10.12 | 3.3.6-server | MUSA 4.3.6 |
| Cambricon MLU590-M9 | amd64 | 3.10.12 | 6.2.11 | CNRT 7.5.0 / CNNL 2.2.1 |
| Ascend 910B3 | arm64 | 3.10.12 | 26.0.rc1 | CANN 8.5.0 |
| Hygon BW1000 | amd64 | 3.10.16 | 6.3.16-V1.1.0a | DTK 26.04.rc4 |
| NVIDIA A800 | amd64 | 3.10.12 | 580.65.06 | CUDA 13.0 · SM80 |

## Testing

### Validation strategy

Each platform uses the same English JFK recording. A functional pass requires matching packages, one visible device and FP16 execution on that device. All seven models must return nonempty text and valid segment times. The tiny transcript must also match the reference word for word. Decoding uses `temperature=0` and `beam_size=1` with VAD and FA disabled.

### Native test framework

The engine uses GoogleTest and CTest. Python bindings and the frontend use pytest. Device checks run through [scripts/run_platform_tests.py](scripts/run_platform_tests.py). After restoring fixtures and configuring `build-test` with `BUILD_TESTS=ON`, run the native tests.

```bash
cmake --build build-test --target ctranslate2_test
ctest --test-dir build-test --output-on-failure --no-tests=error
```

| Suite | Coverage | Local models required |
|---|---|---|
| `env` | Package versions, device discovery and runtime loading | No |
| `smoke` | Tiny transcription and JFK reference check | Yes |
| `integration` | Device, precision, transcript and timestamps for each of seven models, including the tiny check | Yes |

### Run in a container

Follow the [container guide](docker/README.md) to prepare an image with both wheels installed. Set `CT2_IMAGE` to its tag. This example uses the Moore Threads runtime. Set `MODELS` and `JFK` to absolute host paths and use the device mapping for your platform.

```bash
export MODELS="$HOME/models"
export JFK="$HOME/audio/jfk.flac"
docker run --rm --runtime=mthreads -e MTHREADS_VISIBLE_DEVICES=0 \
  -e MUSA_VISIBLE_DEVICES=0 -v "$PWD:/src:ro" -v "$MODELS:/models:ro" \
  -v "$JFK:/input/jfk.flac:ro" -w /src --entrypoint python3.10 "$CT2_IMAGE" \
  scripts/run_platform_tests.py --platform musa --suite integration \
  --models /models --audio /input/jfk.flac
```

### Run individual suites

Prepare the recording and model directories as described in the [user guide](docs/guide.md). The runner reads local files and writes JSON to a fresh output directory. After `env`, choose either scope.

```bash
export MODELS="$HOME/models"
export JFK="$HOME/audio/jfk.flac"
export OUT="$(mktemp -d)"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite smoke \
  --models "$MODELS" --audio "$JFK" --output "$OUT/smoke.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite integration \
  --models "$MODELS" --audio "$JFK" --output "$OUT/integration.json"
```

### Platform functional results

Hardware runs on 2026-12-21 used one accelerator and FP16 Whisper. The seven integration cases include the tiny reference check. Each case corresponds to one model.

| Device | Environment | Tiny transcript | Seven-model integration | Segment timestamps |
|---|---|---|---|---|
| T-Head ZW810E | Pass | Pass | 7/7 | Pass |
| MTT S5000 | Pass | Pass | 7/7 | Pass |
| Cambricon MLU590-M9 | Pass | Pass | 7/7 | Pass |
| Ascend 910B3 | Pass | Pass | 7/7 | Pass |
| Hygon BW1000 | Pass | Pass | 7/7 | Pass |
| NVIDIA A800 | Pass | Pass | 7/7 | Pass |

The seven models are `tiny`, `tiny.en`, `base.en`, `small`, `small.en`, `distil-large-v3.5-ct2`, `large-v3`. See the [user guide](docs/guide.md) for commands and output fields and the [documentation index](docs/README.md) for additional guides.

## Upstream projects and licenses

- CTranslate2 4.9.3 · [Upstream README](README_UPSTREAM.md) · [License](LICENSE)
- faster-whisper 1.2.1 · [Upstream README](faster-whisper/README_UPSTREAM.md) · [License](faster-whisper/LICENSE)
- [Attribution](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
- Porting and validation by the iFLYTEK Audio Project Team (科大讯飞音频项目组). Use model weights and tokenizers under their respective licenses. The Hygon wheel has a separate license notice.
