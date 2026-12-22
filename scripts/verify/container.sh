#!/usr/bin/env bash
# Use a new temporary installation for the two selected release wheels.
set -eo pipefail
platform=$1
suite=$2
scripts=/src/scripts
deps_root=${CT2_DEPS_ROOT:-/opt/ct2-deps}
mate_root=${CT2_MATE_ROOT:-/opt/ct2-mate}
py=python3.10
case "$platform" in
  npu)
    source "${ASCEND_HOME_PATH:-/usr/local/Ascend/cann-8.5.0}/set_env.sh"
    export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/driver:${LD_LIBRARY_PATH:-}"
    if [[ -d "$deps_root" ]]; then export PYTHONPATH="$deps_root:${PYTHONPATH:-}"; fi
    ;;
  mlu)
    export LD_LIBRARY_PATH="/usr/local/neuware/lib64:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$deps_root/python-deps:$deps_root/eval-deps:${PYTHONPATH:-}"
    ;;
  musa)
    if [[ -x "$deps_root/venv/bin/python3" ]]; then py="$deps_root/venv/bin/python3"; fi
    export LD_LIBRARY_PATH="/usr/local/musa/lib:$mate_root/tvm_ffi/lib:$deps_root/native/lib:${LD_LIBRARY_PATH:-}"
    ;;
  dcu)
    if [[ -x /opt/ct2/venv/bin/python ]]; then py=/opt/ct2/venv/bin/python; fi
    export CT2_CUDA_ALLOW_FP16=1
    ;;
  ppu)
    if [[ -f /usr/local/PPU_SDK/envsetup.sh ]]; then source /usr/local/PPU_SDK/envsetup.sh; fi
    ;;
  nvidia) ;;
  *) exit 2 ;;
esac
set -u
if [[ $platform != nvidia ]]; then
  export PYTHONPATH="/tmp/pair:${PYTHONPATH:-}"
  export LD_LIBRARY_PATH="/tmp/pair/ctranslate2:${LD_LIBRARY_PATH:-}"
  files=$("$py" "$scripts/release/verify_pair.py" "$platform" /wheels --names)
  mapfile -t pair <<< "$files"
  [[ ${#pair[@]} == 2 ]]
  install=(--no-index --no-compile --target /tmp/pair)
  if [[ -d /wheelhouse ]]; then
    install+=(--find-links=/wheelhouse)
  else
    install+=(--no-deps)
  fi
  "$py" -m pip install "${install[@]}" "/wheels/${pair[0]}" "/wheels/${pair[1]}"
  "$py" - <<'PY'
from pathlib import Path
import sys
import ctranslate2
import faster_whisper

for mod in (ctranslate2, faster_whisper):
    if not Path(mod.__file__).resolve().is_relative_to("/tmp/pair"):
        sys.exit(f"Unexpected import: {mod.__name__}")
PY
fi
exec "$py" "$scripts/run_platform_tests.py" --platform "$platform" --suite "$suite" \
  --models /models --audio /input/jfk.flac
