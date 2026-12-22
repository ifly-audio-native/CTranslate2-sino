# Installation · ctranslate2-sino v1.0.0

Download assets from [v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0). The filenames below are case-sensitive. For the scripts, clone [the repository](https://github.com/ifly-audio-native/CTranslate2-sino) and run them from its root. The [model guide](models.md) covers test inputs.

**Updated files, 2026-12-22.** If you downloaded an earlier copy of v1.0.0, download a fresh `SHA256SUMS` and both wheels into an empty directory. Verify them with the current checkout. Use a fresh Python environment or install the two verified files with `pip install --force-reinstall --no-deps --no-cache-dir` in an environment that already has all dependencies. The Hygon vendor package and notice are unchanged.

Choose **one** backend for the machine and the shared frontend `faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl`. All accelerator wheels install the same ctranslate2 distribution. Use a fresh environment per platform and explicit filenames; the Python tag does not select the hardware. Obtain SDKs and drivers from their vendors. These files contain no driver or SDK installer.

| Platform | CT2 wheel | device |
| --- | --- | --- |
| PPU | `ctranslate2-4.9.3+ppu.1.0.0-cp310-cp310-linux_x86_64.whl` | `cuda` |
| MUSA | `ctranslate2-4.9.3+musa.1.0.0-cp310-cp310-linux_x86_64.whl` | `cuda` |
| MLU | `ctranslate2-4.9.3+mlu.1.0.0-cp310-cp310-linux_x86_64.whl` | `mlu` |
| NPU | `ctranslate2-4.9.3+ascend.1.0.0-cp310-cp310-linux_aarch64.whl` | `ascend` |
| DCU | `ctranslate2-4.8.3+hygon.1.0.0-cp310-cp310-linux_x86_64.whl` | `cuda` |

| Platform | Accelerator | OS / CPU | Python | Driver | SDK |
| --- | --- | --- | --- | --- | --- |
| PPU | T-Head ZW810E | Ubuntu 22.04 / x86_64 | 3.10.13 | 1.4.1-816bc0 | PPU SDK 1.5.0-c4d23a |
| MUSA | MTT S5000 | Ubuntu 22.04.5 / x86_64 | 3.10.12 | 3.3.6-server | MUSA 4.3.6 |
| MLU | Cambricon MLU590-M9 | Ubuntu 22.04 / x86_64 | 3.10.12 | 6.2.11 | CNRT 7.5.0 / CNNL 2.2.1 |
| NPU | Ascend 910B3 | Ubuntu 22.04.5 / aarch64 | 3.10.12 | 26.0.rc1 | CANN 8.5.0 |
| DCU | Hygon BW1000 (gfx936) | Debian 12 / x86_64 | 3.10.16 | 6.3.16-V1.1.0a | DTK 26.04.rc4 |

- **PPU** — CUDA-compatible runtime 12.6.37, cuBLAS 12.6.0.22, cuDNN 8.9.5, MKL ILP64, Intel OpenMP.
- **MUSA** — muBLAS 1.10.6, OpenBLAS 0.3.20 pthread, GNU OpenMP, MATE 0.2.8.post2, TVM-FFI 0.1.11.post1+musa.1.
- **MLU** — CNDRV 3.5.3, CNNL Extra 2.3.1, OpenBLAS 0.3.20 OpenMP, GNU OpenMP, static oneDNN 3.1.1.
- **NPU** — AscendCL, ACLNN, OPP 8.5.0, OpenBLAS.
- **DCU** — HIP, HIPBLAS, HIPRAND, OpenMP, bundled OpenBLAS 0.3.20 pthread.

NVIDIA A800 uses the [CUDA source build](guide.md#nvidia-a800). Its device name is `cuda`.

## 1. Prepare the environment

Make just one accelerator visible via its vendor runtime. Activate the SDK environment, including CANN and the driver libraries for Ascend, Neuware for MLU or DTK for DCU. Avoid adding a previous CT2 build to LD_LIBRARY_PATH. Ensure TVM-FFI can load for MUSA. Use the attention guide for optional kernels. For DCU also set `export CT2_CUDA_ALLOW_FP16=1`. Use a nonprivileged account defined in the container image. Confirm that the single visible device can be queried before loading the model. With CANN, use the logical index 0 when the runtime already exposes only one device. Check the device mapping inside the container.

## 2. Verify and install

From the current main checkout, use the offline checker below before installing a selective download. It pins the v1.0.0 manifest digest and checks both wheel archives and the Hygon notice when applicable. Use a single platform key from `ppu`, `musa`, `mlu`, `npu`, `dcu`.

```bash
python3.10 scripts/release/verify_pair.py ppu "$HOME/ct2-wheels"
```

For a manual check, obtain the SHA256SUMS digest from the v1.0.0 release description and verify the manifest before checking the individual files.

The example is for PPU. Replace BACKEND and DEVICE with the exact table entries. With a complete download run `sha256sum -c SHA256SUMS`. A selective download can use the loop below. Use a trusted copy of the checksum file. Hygon users also need the matching LICENSE-NOTICE.md.

```bash
set -e
# From the directory containing the downloaded assets
python3.10 -m venv .venv
. .venv/bin/activate
BACKEND=ctranslate2-4.9.3+ppu.1.0.0-cp310-cp310-linux_x86_64.whl
FRONTEND=faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl
export DEVICE=cuda
# For a selective download, verify both filenames and require both matches.
set -- "$BACKEND" "$FRONTEND"
case "$BACKEND" in
  *+hygon.*)
    export CT2_CUDA_ALLOW_FP16=1
    set -- "$@" "ctranslate2-4.8.3+hygon.1.0.0-LICENSE-NOTICE.md"
    ;;
esac
for f in "$@"; do
  awk -v f="$f" '$2==f {print}' SHA256SUMS | sha256sum -c - || exit 1
done
python -m pip install "./$BACKEND" "./$FRONTEND"
python -m pip check
```

For offline installation, supply the Python dependencies with `--no-index --find-links /path/to/wheelhouse`. On MUSA include the directory containing libtvm_ffi.so in the runtime library search path.

## 3. Check device execution

Reset the FA switches as described in [the FA guide](flash-attention.md). Export MODEL pointing to a converted tiny model directory including its tokenizer, and AUDIO pointing to a short local English speech recording. Start Python outside the source checkout. Check the package locations with `python -c "import ctranslate2 as c, faster_whisper as w; print(c.__version__, c.__file__, w.__version__, w.__file__)"`. Expect 1.2.1 and CT2 4.9.3, or 4.8.3 on DCU.

```python
import os
from faster_whisper import WhisperModel

device = os.environ["DEVICE"]
model = WhisperModel(os.environ["MODEL"], device=device, device_index=0,
                     compute_type="float16", flash_attention=False,
                     cpu_threads=1, num_workers=1, local_files_only=True)
segments, info = model.transcribe(os.environ["AUDIO"], language="en",
                                  beam_size=1, temperature=0.0, vad_filter=False)
print(info.duration, " ".join(s.text.strip() for s in segments))
```

For the tiny JFK fixture, add --jfk to check the 22 normalized words. Omit that flag for other recordings. For a device and library-path check with a local model and recording, run the [installation check](../scripts/verify/installation.py) from the checkout. For example, use `python scripts/verify/installation.py ppu "$MODEL" "$AUDIO"` for PPU.

## 4. Direct encoder check

This example uses a tiny model with 80 Mel bins. The zeros exercise the encoder interface only. Use the model's real features for transcription.

```python
import os
import ctranslate2 as ct
import numpy as np

model = ct.models.Whisper(os.environ["MODEL"], device=os.environ["DEVICE"],
                          device_index=0, compute_type="float16", flash_attention=False)
features = ct.StorageView.from_array(np.zeros((1, 80, 3000), dtype=np.float32))
print(model.device, model.compute_type, model.encode(features).shape)
```
