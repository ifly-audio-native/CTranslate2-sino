#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
project=$(python3.10 "$root/scripts/project_version.py" --build)
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
out="$root/dist"
mkdir -p "$out"
cd "$work"
cmake -S "$root" -B native -DCMAKE_BUILD_TYPE=Release \
 -DOPENMP_RUNTIME=INTEL -DWITH_MKL=ON -DWITH_CUDA=ON -DWITH_MUSA=OFF \
 -DWITH_CUDNN=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCUDAToolkit_ROOT=/usr/local/PPU_SDK/CUDA_SDK -DCMAKE_CUDA_COMPILER=/usr/local/PPU_SDK/CUDA_SDK/bin/nvcc \
 -DWITH_FLASH_ATTN=ON -DWITH_TENSOR_PARALLEL=OFF -DWITH_DNNL=OFF -DWITH_RUY=OFF -DBUILD_TESTS=OFF -DBUILD_CLI=OFF -DBUILD_SHARED_LIBS=ON
cmake --build native --target ctranslate2 -j"${JOBS:-8}"
cmake --install native --prefix "$work/install"
cp -r "$root/python" "$work/bindings"
cd "$work/bindings"
cp "$root/LICENSE" ./LICENSE
python3.10 - <<'PY'
from pathlib import Path
p=Path("setup.py")
s=p.read_text()
i=s.index('elif sys.platform == "linux":')
j=s.index("ctranslate2_module",i)
p.write_text(s[:i]+'''elif sys.platform == "linux":
    cflags += ["-fPIC", "-g0"]
    ldflags += ["-Wl,--strip-debug", "-Wl,-rpath,$ORIGIN"]
    package_data["ctranslate2"] = ["libctranslate2.so.4"]

'''+s[j:])
p=Path("ctranslate2/__init__.py")
s=p.read_text()
assert s.startswith('import sys\n')
p.write_text(s.replace('import sys\n','''import sys

# Make the linked MKL symbols available to the dynamically loaded ISA libraries.
import ctypes as _ctypes
from pathlib import Path as _Path
_ppu_native = _ctypes.CDLL(str(_Path(__file__).with_name("libctranslate2.so.4")),
                          mode=_ctypes.RTLD_GLOBAL)
''',1))
PY
install -m755 "$work/install"/lib/libctranslate2.so.4.9.3 ctranslate2/libctranslate2.so.4
export CMAKE_BUILD_PARALLEL_LEVEL=8 SOURCE_DATE_EPOCH=1767225600
CTRANSLATE2_ROOT="$work/install" CT2_LOCAL_VERSION="ppu.$project" python3.10 setup.py bdist_wheel -d "$out"
python3.10 "$root/scripts/build/finalize_wheel.py" "$out/ctranslate2-4.9.3+ppu.$project-cp310-cp310-linux_x86_64.whl"
