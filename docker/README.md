# SDK images for Whisper

[User guide](../docs/guide.md) · [中文用户指南](../docs/guide_zh.md) · [Versions](../docs/supported-platforms.md)

Use a vendor-provided Linux SDK base with Python 3.10, pip, matching driver access and all wheel dependencies. The base image is supplied separately. The project [Dockerfile](Dockerfile) installs one wheel pair offline for a functional test. Keep models, audio, the checkout and local reports outside the build context.

| Platform | Architecture | SDK in the base | Device access |
|---|---|---|---|
| PPU ZW810E | amd64 | PPU SDK 1.5.0 | T-Head runtime, one CUDA-compatible device |
| MTT S5000 | amd64 | MUSA 4.3.6, MATE, TVM-FFI | mthreads runtime, one visible card |
| MLU590 | amd64 | CNRT 7.5.0, CNNL 2.2.1, CNNL Extra | Cambricon runtime and device nodes |
| Ascend 910B3 | arm64 | CANN 8.5.0, ACLNN | Ascend runtime, driver and device nodes |
| Hygon BW1000 | amd64 | DTK 26.04.rc4 | HIP runtime, KFD and the chosen render device |
| NVIDIA A800 | amd64 | CUDA 13.0 | NVIDIA runtime with SM80, [source build](../docs/guide.md#nvidia-a800) |

## Build a test image

Supply `BASE` as your vendor image reference and `WHEELS` as an absolute directory containing the selected pair and trusted SHA256SUMS. The example selects MUSA. Run from the repository root with Bash. Use the installed driver and matching runtime to expose the selected accelerator. For a private base, authenticate to your own registry before pulling.

```bash
set -euo pipefail
: "${BASE:?set BASE to the vendor SDK image}"
: "${WHEELS:?set WHEELS to the release directory}"
docker pull "$BASE"
BACKEND=ctranslate2-4.9.3+musa.1.0.0-cp310-cp310-linux_x86_64.whl
FRONTEND=faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl
context="$(mktemp -d)"
cp "$WHEELS/$BACKEND" "$WHEELS/$FRONTEND" "$context/"
export CT2_IMAGE=ct2-local:musa-v1.0.0
docker build --network=none -t "$CT2_IMAGE" -f docker/Dockerfile \
  --build-arg BASE="$BASE" --build-arg BACKEND="$BACKEND" \
  --build-arg BACKEND_SHA256="$(awk -v f="$BACKEND" '$2==f {print $1}' "$WHEELS/SHA256SUMS")" \
  --build-arg FRONTEND_SHA256="$(awk -v f="$FRONTEND" '$2==f {print $1}' "$WHEELS/SHA256SUMS")" \
  "$context"
```

## Run the check

Set `MODELS` and `JFK` as in the user guide. Use [the MUSA example](../README.md#run-in-a-container) for the full command. On each platform first run the environment suite with `python3.10 scripts/run_platform_tests.py --platform "$PLATFORM" --suite env` inside the configured container. For DCU set `CT2_CUDA_ALLOW_FP16=1` and select an unprivileged account present in the image.
