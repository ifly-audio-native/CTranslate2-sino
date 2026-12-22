#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../faster-whisper"
project=$(python3 ../scripts/project_version.py --build)
asset=faster_whisper/assets/silero_vad_v6.onnx
if [[ ! -s $asset ]]; then
  mkdir -p "$(dirname "$asset")"
  curl -fsSL "https://raw.githubusercontent.com/SYSTRAN/faster-whisper/9fa78645d7913ff9d94d0907a2156526b19b4556/$asset" -o "$asset.tmp"
  echo "914fd98ac0a73d69ba1e70c9b1d66acb740eff90500dfde08b89a961b168a6a9  $asset.tmp" | sha256sum -c -
  mv "$asset.tmp" "$asset"
fi
echo "914fd98ac0a73d69ba1e70c9b1d66acb740eff90500dfde08b89a961b168a6a9  $asset" | sha256sum -c -
SOURCE_DATE_EPOCH=1767225600 CT2_LOCAL_VERSION="sino.$project" python3 setup.py bdist_wheel
python3 ../scripts/build/finalize_wheel.py "dist/faster_whisper-1.2.1+sino.$project-py3-none-any.whl"
