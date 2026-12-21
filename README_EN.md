# CTranslate2-sino

[简体中文](README.md) · [Project version 1.0.0](VERSION) · [Download v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) · [Choose and install wheels](docs/installation.md) · [Prepare inputs](docs/guide.md#2-prepare-the-model-and-recording) · [Accuracy and reproduction](docs/benchmark.md) · [FlashAttention](docs/flash-attention.md)

Run Whisper transcription on six accelerator platforms with one Python API. This repository integrates [CTranslate2 4.9.3](https://github.com/OpenNMT/CTranslate2) and [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper). Hygon uses its vendor's CT2 4.8.3 backend.

## Porting and validation team

The **iFLYTEK Audio Project Team** (科大讯飞音频国产化项目组) maintains and validates this multi-platform integration.

- The team adapts the CTranslate2 backends for T-Head, Moore Threads, Cambricon and Ascend, and integrates Hygon’s vendor-supplied HIP backend.
- It integrates faster-whisper with a common interface for device selection, transcription and segment timestamps. The team maintains the build scripts, wheels and platform guides.
- It verifies single-device FP16 transcription, text and segment timestamps for seven Whisper models on the five platforms and NVIDIA A800. It checks FlashAttention kernel execution on supported devices.

SYSTRAN, OpenNMT, Moore Threads and their respective contributors retain copyright in the upstream code. See [upstream projects and licenses](#upstream-projects-and-licenses).

## Supported platforms

**Start by finding your device below.** For PPU, MUSA, MLU, Ascend or Hygon, download one backend wheel, the shared frontend wheel and `SHA256SUMS` from [Releases](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0). Keep the separate `LICENSE-NOTICE.md` with Hygon's wheel. For NVIDIA A800, follow the [CUDA source build](docs/guide.md#nvidia-a800).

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

The Python wheels work without compiling submodules. Clone the current main branch for the verification scripts below. To reproduce the exact first release, check out `v1.0.0` separately.

```bash
git clone https://github.com/ifly-audio-native/CTranslate2-sino.git
cd CTranslate2-sino
```

Prepare the Linux driver and SDK for your accelerator. This example installs the PPU pair from the repository root. Place both wheels and `SHA256SUMS` in `$HOME/ct2-wheels` and expose one accelerator. For another backend, use the matching files, `PLATFORM` and `DEVICE`. Run the commands in Bash.

```bash
set -e
export PLATFORM=ppu
export DEVICE=cuda
export WHEELS="$HOME/ct2-wheels"
export MODEL="$HOME/models/tiny"
export AUDIO="$HOME/audio/jfk.flac"
python3.10 -m venv .venv
. .venv/bin/activate
verified=$(python scripts/release/verify_pair.py "$PLATFORM" "$WHEELS" --names)
mapfile -t pair <<< "$verified"
python -m pip install "$WHEELS/${pair[0]}" "$WHEELS/${pair[1]}"
python -m pip check
if [ "$PLATFORM" = dcu ]; then export CT2_CUDA_ALLOW_FP16=1; fi
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite env
```

To build from source, run `git submodule update --init --recursive` and follow the [backend guide](docs/build.md). Run `bash scripts/build/frontend.sh` for the shared frontend. The [user guide](docs/guide.md) covers optional test dependencies and model conversion.

## Usage

Start with [tiny and the JFK recording](docs/guide.md#2-prepare-the-model-and-recording). Set `MODEL` to a local CT2 model directory containing `model.bin` and `tokenizer.json`. Set `AUDIO` to an English recording. The examples use logical device 0.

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

**Planned dependency image filenames** (upload pending)

| Platform | Image archive |
|---|---|
| Ascend 910B3 | `ct2-ascend-910b-py310_v1.0.0-arm64.tar` |
| Hygon BW1000 | `ct2-hygon-bw1000-py310_v1.0.0-amd64.tar` |
| Cambricon MLU590-M9 | `ct2-mlu-mlu590-py310_v1.0.0-amd64.tar` |
| MTT S5000 | `ct2-mtt-s5000-py310_v1.0.0-amd64.tar` |
| T-Head ZW810E | `ct2-t-head-zw810e-py310_v1.0.0-amd64.tar` |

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

The engine uses GoogleTest and CTest. Python bindings and the frontend use pytest. Device checks run through [scripts/run_platform_tests.py](scripts/run_platform_tests.py). After [restoring fixtures](docs/testing.md) and configuring `build-test` with `BUILD_TESTS=ON`, run the native tests.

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

With the local dependency image, mount the release wheels and run tiny. This example uses the local Moore Threads image. See the [container guide](docker/README.md) for image tags, offline loading, registry pulls, device mappings and source builds. Prepare [the tiny model](docs/models.md) under `$HOME/models/tiny`.

```bash
set -e
(
export PLATFORM=musa CARD=0
export CT2_IMAGE=ct2-mtt-s5000-py310:v1.0.0-rc.3-mate-amd64
export WHEELS="$HOME/ct2-wheels" MODELS="$HOME/models"
python3 scripts/build/fetch_assets.py --group jfk
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
bash docker/run.sh "$PLATFORM" smoke
)
```

### Run individual suites

Activate the virtual environment containing the wheels. Prepare the recording and model directories as described in the [user guide](docs/guide.md). The runner reads local files and writes JSON to a fresh output directory. After `env`, choose either scope.

```bash
export MODELS="$HOME/models"
export JFK="${JFK:-$HOME/audio/jfk.flac}"
export OUT="$(mktemp -d)"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite smoke \
  --models "$MODELS" --audio "$JFK" --output "$OUT/smoke.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite integration \
  --models "$MODELS" --audio "$JFK" --output "$OUT/integration.json"
```

### Platform functional results

On 2026-12-21, each platform ran all seven Whisper models in FP16 on one accelerator. Each model transcribed the same JFK recording. A score of 7/7 means all seven passed, including the word-for-word reference check for `tiny`.

| Device | Environment | Tiny transcript | Seven-model integration | Segment timestamps |
|---|---|---|---|---|
| T-Head ZW810E | Pass | Pass | 7/7 | Pass |
| MTT S5000 | Pass | Pass | 7/7 | Pass |
| Cambricon MLU590-M9 | Pass | Pass | 7/7 | Pass |
| Ascend 910B3 | Pass | Pass | 7/7 | Pass |
| Hygon BW1000 | Pass | Pass | 7/7 | Pass |
| NVIDIA A800 | Pass | Pass | 7/7 | Pass |

The seven models are `tiny`, `tiny.en`, `base.en`, `small`, `small.en`, `distil-large-v3.5-ct2`, `large-v3`. See the [user guide](docs/guide.md) for commands and output fields and the [documentation index](docs/README.md) for additional guides.

#### LibriSpeech word error rate (WER)

The five accelerator scores come from the [v1.0.0 release benchmark](docs/benchmark.md#4-word-error-rate). The NVIDIA A800 baseline comes from a separate CTranslate2 4.9.3 run. Both evaluations used the full splits, one utterance at a time, with `beam_size=5` and FlashAttention disabled.

Lower WER is better. The relative change in parentheses uses the WER values shown to three decimal places. It equals `(platform WER − A800 WER) / A800 WER × 100%`. A negative value means a lower WER than the A800 baseline.

`distil-large-v3.5` refers to the `distil-large-v3.5-ct2` model in this repository. For `tiny` and `large-v3`, [tokenizers vary across platforms](docs/benchmark.md#2-models-and-datasets).

**TEST_CLEAN**

| Whisper model | NVIDIA<br>A800 | Ascend<br>910B | Cambricon<br>MLU590 | MTT<br>S5000 | T-Head<br>PPU | Hygon<br>BW1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 7.231% | 7.237%<br>(+0.08%) | 7.249%<br>(+0.25%) | 7.249%<br>(+0.25%) | 7.249%<br>(+0.25%) | 7.250%<br>(+0.26%) |
| `tiny.en` | 6.349% | 6.360%<br>(+0.17%) | 6.362%<br>(+0.20%) | 6.339%<br>(-0.16%) | 6.052%<br>(-4.68%) | 6.035%<br>(-4.95%) |
| `base.en` | 4.774% | 4.759%<br>(-0.31%) | 4.768%<br>(-0.13%) | 4.778%<br>(+0.08%) | 4.770%<br>(-0.08%) | 4.782%<br>(+0.17%) |
| `small` | 3.852% | 3.855%<br>(+0.08%) | 3.872%<br>(+0.52%) | 3.861%<br>(+0.23%) | 3.844%<br>(-0.21%) | 3.852%<br>(0.00%) |
| `small.en` | 3.745% | 3.745%<br>(0.00%) | 3.737%<br>(-0.21%) | 3.745%<br>(0.00%) | 3.739%<br>(-0.16%) | 3.745%<br>(0.00%) |
| `distil-large-v3.5` | 2.954% | 2.942%<br>(-0.41%) | 2.954%<br>(0.00%) | 2.960%<br>(+0.20%) | 2.960%<br>(+0.20%) | 2.956%<br>(+0.07%) |
| `large-v3` | 3.140% | 3.140%<br>(0.00%) | 3.150%<br>(+0.32%) | 3.142%<br>(+0.06%) | 3.146%<br>(+0.19%) | 3.146%<br>(+0.19%) |

**TEST_OTHER**

| Whisper model | NVIDIA<br>A800 | Ascend<br>910B | Cambricon<br>MLU590 | MTT<br>S5000 | T-Head<br>PPU | Hygon<br>BW1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 15.542% | 15.588%<br>(+0.30%) | 15.536%<br>(-0.04%) | 15.553%<br>(+0.07%) | 15.549%<br>(+0.05%) | 15.551%<br>(+0.06%) |
| `tiny.en` | 14.441% | 14.458%<br>(+0.12%) | 14.426%<br>(-0.10%) | 14.443%<br>(+0.01%) | 14.432%<br>(-0.06%) | 14.428%<br>(-0.09%) |
| `base.en` | 10.899% | 10.920%<br>(+0.19%) | 10.922%<br>(+0.21%) | 10.892%<br>(-0.06%) | 10.895%<br>(-0.04%) | 10.888%<br>(-0.10%) |
| `small` | 7.841% | 7.839%<br>(-0.03%) | 7.839%<br>(-0.03%) | 7.823%<br>(-0.23%) | 7.837%<br>(-0.05%) | 7.848%<br>(+0.09%) |
| `small.en` | 7.321% | 7.327%<br>(+0.08%) | 7.319%<br>(-0.03%) | 7.317%<br>(-0.05%) | 7.319%<br>(-0.03%) | 7.315%<br>(-0.08%) |
| `distil-large-v3.5` | 5.554% | 5.537%<br>(-0.31%) | 5.558%<br>(+0.07%) | 5.556%<br>(+0.04%) | 5.554%<br>(0.00%) | 5.550%<br>(-0.07%) |
| `large-v3` | 4.856% | 4.864%<br>(+0.16%) | 4.866%<br>(+0.21%) | 4.874%<br>(+0.37%) | 4.851%<br>(-0.10%) | 4.858%<br>(+0.04%) |

## Known limitations and test scope

- The 7/7 count covers the JFK recording alone. LibriSpeech WER uses the reference word count for the entire split.
- Hygon BW1000 uses the vendor 4.8.3 backend without FA. Start with the validated B1 or B32 for large-v3. Larger batches can exhaust memory or produce empty transcripts. Check every result.
- On MUSA, MATE accelerates encoder self-attention only. The functional results cover single-device FP16 Whisper transcription at temperature 0. Quantized and stochastic sampling paths have separate test coverage.
- When splitting long recordings into 30-second windows, tiny can reach the generation limit on very short final windows. Inspect the final text and timestamps.
- Include a [sanitized test summary](docs/testing.md) and build details in bug reports. For potential security issues follow the [private reporting instructions](SECURITY.md).

## Compatibility changes

- Applications keep the `ctranslate2` and `faster_whisper` imports, the CT2 model format and a common `WhisperModel` interface.
- T-Head uses a CUDA-compatible runtime. Moore Threads uses muBLAS and MATE. Cambricon uses CNNL and tiled FP16 Dense operations. Ascend uses AscendCL and ACLNN. Hygon provides its HIP backend.
- The shared frontend keeps the end-of-text token available during automatic suppression and provides audio decoding, transcription and segment timestamps.

## Upstream projects and licenses

- CTranslate2 4.9.3 · [Upstream README](README_UPSTREAM.md) · [License](LICENSE)
- faster-whisper 1.2.1 · [Upstream README](faster-whisper/README_UPSTREAM.md) · [License](faster-whisper/LICENSE)
- [Attribution](NOTICE) · [Third-party notices](THIRD_PARTY_NOTICES.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)
- Use model weights and tokenizers under their respective licenses. The Hygon wheel has a separate license notice.
