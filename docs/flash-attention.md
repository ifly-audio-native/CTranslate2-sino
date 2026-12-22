# ctranslate2-sino v1.0.1 · FlashAttention 编译与使用

适用范围为 Linux、CPython 3.10、单卡 FP16 Whisper。使用配套 wheel 时直接看第 2 节。自行编译时先按第 1 节选择后端。公开 benchmark 保持 FA 关闭。

[各平台完整构建命令](build.md) · [安装与 wheel 选择](installation.md)

| 平台及后端包 | CMake 关键配置 | Python 设备 | 启用时的 flash_attention | 生效路径 |
| --- | --- | --- | --- | --- |
| PPU ZW810E · ppu.1.0.1 | WITH_CUDA=ON，WITH_CUDNN=ON，WITH_FLASH_ATTN=ON，CMAKE_CUDA_ARCHITECTURES=80 | cuda | True | PPU SDK 的 CUDA 兼容 FA2 |
| MUSA S5000 · musa.1.0.1 | WITH_MUSA=ON，MUSA_ARCH=31，WITH_FLASH_ATTN=ON，指定 MUSA_MATE_TVM_FFI_ROOT | cuda | True | MATE 编码器自注意力 |
| MLU590 · mlu.1.0.1 | WITH_MLU=ON，WITH_MLU_FUSED_ATTENTION=ON，WITH_FLASH_ATTN=OFF | mlu | False | 另设 CNNL 环境变量 |
| 昇腾 910B3 · ascend.1.0.1 | WITH_ASCEND=ON，WITH_FLASH_ATTN=OFF，WITH_CUDNN=OFF，WITH_TENSOR_PARALLEL=OFF | ascend | False | 另设 CANN 环境变量 |
| NVIDIA A800 · 源码构建 | WITH_CUDA=ON，WITH_FLASH_ATTN=ON，WITH_CUDNN=OFF，CMAKE_CUDA_ARCHITECTURES=80 | cuda | True | CUDA FA2 |
| 海光 BW1000 · hygon.1.0.0 | 厂商 CT2 4.8.3，不支持 FA | cuda | False | 标准注意力路径 |

## 1. 自行编译

FA 能力由 CT2 原生库提供。前端 faster-whisper 1.2.1 使用同一份通用 wheel，无需按 FA 开关分别构建。编译进后端后，正常运行仍需按第 2 节启用。若此前的后端没有编入所需能力，应重新构建原生库、重新打包并安装对应 wheel。

可先按[镜像说明](../docker/README.md)准备带工具链的依赖环境。从 ctranslate2-sino 源码根目录执行，先恢复子模块和厂商环境。每个平台使用独立、干净的构建目录。以下示例使用 v1.0.1 构建配置，路径按实际安装位置调整。各平台只执行对应的一组命令。

### 平头哥 PPU

准备 SDK 1.5.0-c4d23a、兼容 cuDNN 8.9.5、MKL ILP64、Intel OpenMP、CUTLASS 和工具链。打包脚本默认 SDK 路径为 /usr/local/PPU_SDK，内置上表的 FA2 开关。

```bash
bash scripts/build/ppu.sh
```

使用脚本时会在临时目录中编译并输出后端 wheel 到 dist。若需要保留 CMakeCache.txt，请改用构建指南第 4 节的手动构建。

### 摩尔线程 MUSA

使用 S5000 的 mp_31、MUSA SDK 4.3.6、MATE 0.2.8.post2 和配套 TVM-FFI 0.1.11.post1+musa.1。准备 muThrust、muAlg 头文件以及 OpenBLAS。编译脚本要求 MUSA_HOME 指向含 bin/mcc 的工具链根目录。CT2_NATIVE_ROOT 下应有 muthrust 和 mualg。

```bash
export MUSA_HOME=/usr/local/musa
export CT2_NATIVE_ROOT=/path/to/ct2-deps/native
export TVM_FFI_ROOT=/path/to/ct2-mate/tvm_ffi
test -f "$TVM_FFI_ROOT/include/tvm/ffi/extra/musa/base.h" || exit 1
test -f "$TVM_FFI_ROOT/lib/libtvm_ffi.so" || exit 1
chmod +x scripts/build/mcc.sh
cmake -S . -B build-musa -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_CLI=OFF -DBUILD_TESTS=OFF -DWITH_MUSA=ON -DMUSA_ARCH=31 \
  -DWITH_FLASH_ATTN=ON -DMUSA_MATE_TVM_FFI_ROOT="$TVM_FFI_ROOT" \
  -DMUSA_TOOLKIT_ROOT_DIR="$MUSA_HOME" -DMUSA_MCC_EXECUTABLE="$PWD/scripts/build/mcc.sh" \
  -DMUSA_THRUST_INCLUDE_DIR="$CT2_NATIVE_ROOT/muthrust" \
  -DMUSA_CUB_INCLUDE_DIR="$CT2_NATIVE_ROOT/mualg" \
  -DWITH_CUDA=OFF -DWITH_CUDNN=OFF -DWITH_MKL=OFF -DWITH_OPENBLAS=ON \
  -DOPENMP_RUNTIME=COMP -DOPENBLAS_INCLUDE_DIR="$(pkg-config --variable=includedir openblas)" \
  -DOPENBLAS_LIBRARY="$(pkg-config --variable=libdir openblas)/libopenblas.so"
cmake --build build-musa --parallel 8
cmake --install build-musa --prefix "$PWD/install-musa"
python3.10 scripts/build/backend.py musa install-musa
```

### 寒武纪 MLU

准备 CNRT 7.5.0、CNNL 2.2.1、CNNL Extra 2.3.1、静态 oneDNN 3.1.1 和 OpenBLAS。CMake 会检查 cnnl_extra.h 与 libcnnl_extra。这里必须使用专属的 WITH_MLU_FUSED_ATTENTION。

```bash
export NEUWARE_HOME=/usr/local/neuware
export ONEDNN_ROOT=/opt/onednn
cmake -S . -B build-mlu -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_CLI=OFF -DBUILD_TESTS=OFF -DWITH_MLU=ON -DWITH_MLU_FUSED_ATTENTION=ON \
  -DWITH_FLASH_ATTN=OFF -DWITH_CUDA=OFF -DWITH_CUDNN=OFF -DWITH_MKL=OFF \
  -DWITH_OPENBLAS=ON -DOPENMP_RUNTIME=COMP -DWITH_DNNL=ON \
  -DDNNL_INCLUDE_DIR="$ONEDNN_ROOT/include" -DDNNL_LIBRARY="$ONEDNN_ROOT/lib/libdnnl.a" \
  -DCMAKE_INSTALL_RPATH= -DCMAKE_INSTALL_RPATH_USE_LINK_PATH=OFF
cmake --build build-mlu --parallel 8
cmake --install build-mlu --prefix "$PWD/install-mlu"
python3.10 scripts/build/backend.py mlu install-mlu
```

### 昇腾 NPU

使用 aarch64、CANN 8.5.0 和配套的 ACLNN、OPP、OpenBLAS。融合路径属于 Ascend 后端。打开 WITH_FLASH_ATTN 会触发本版 CMake 互斥检查。

```bash
export ASCEND_HOME=/usr/local/Ascend/cann-8.5.0
source "$ASCEND_HOME/set_env.sh"
export OPENBLAS_ROOT=/opt/openblas
cmake -S . -B build-ascend -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_LIBDIR=lib \
  -DBUILD_CLI=OFF -DBUILD_TESTS=OFF -DWITH_ASCEND=ON -DASCEND_ROOT="$ASCEND_HOME" \
  -DWITH_FLASH_ATTN=OFF -DWITH_CUDA=OFF -DWITH_CUDNN=OFF -DWITH_TENSOR_PARALLEL=OFF \
  -DWITH_MKL=OFF -DWITH_OPENBLAS=ON -DOPENMP_RUNTIME=COMP \
  -DOPENBLAS_INCLUDE_DIR="$OPENBLAS_ROOT/include" -DOPENBLAS_LIBRARY="$OPENBLAS_ROOT/lib/libopenblas.a"
cmake --build build-ascend --parallel 8
cmake --install build-ascend --prefix "$PWD/install-ascend"
python3.10 scripts/build/backend.py ascend install-ascend
```

### NVIDIA A800

使用 CUDA 13.0 和 SM80，按[源码构建示例](guide_zh.md#nvidia-a800)准备 CTranslate2 4.9.3 和 faster-whisper 1.2.1。编译时启用 WITH_FLASH_ATTN。

### 海光 DCU

海光 BW1000 使用厂商提供的 CTranslate2 4.8.3 后端。该版本不支持 FlashAttention，使用标准注意力实现。

### 检查编译选项

手动构建后，在源码根目录按实际平台设置 BUILD。backend.py 生成的 wheel 带有平台和项目版本标识，安装时请指定实际文件名。

```bash
BUILD=build-mlu
grep -E '^(WITH_(FLASH_ATTN|MLU_FUSED_ATTENTION|CUDA|CUDNN|MUSA|MLU|ASCEND|TENSOR_PARALLEL)|MUSA_ARCH|MUSA_MATE_TVM_FFI_ROOT|CMAKE_CUDA_ARCHITECTURES):' "$BUILD/CMakeCache.txt"
```

## 2. 运行时启用

安装一份后端 wheel 和一份通用前端 wheel。退出源码树后，在目标 Python 环境中执行。用一个进程访问一张卡。先重置开关，再从下面选择对应平台。修改开关后重新启动 Python 进程，避免复用后端已缓存的开关值。

```bash
export MODEL=/path/to/ct2-tiny
export AUDIO=/path/to/jfk.flac
unset CT2_MLU_COMPARE_CNNL_ENCODER_FA CT2_MLU_COMPARE_CNNL_DECODER_FA
unset CT2_MLU_COMPARE_CNNL_CACHED_KV CT2_MLU_COMPARE_CNNL_CACHED_CROSS_ONLY
unset CT2_ASCEND_FUSED_ATTENTION
export USE_FA=0
```

**PPU 和 NVIDIA A800**

```bash
export DEVICE=cuda USE_FA=1
```

**MUSA**　需另行准备匹配的 launcher 和 MUBIN。路径按实际安装位置修改。MATE 用于 FP16、每头 64 维、双向编码器自注意力，解码器使用普通注意力。

```bash
export DEVICE=cuda USE_FA=1
export CT2_MUSA_MATE_LAUNCHER=/path/to/launcher.so
export CT2_MUSA_MATE_KERNEL=/path/to/kernel.mubin
export LD_LIBRARY_PATH="/path/to/ct2-mate/tvm_ffi/lib:${LD_LIBRARY_PATH:-}"
test -r "$CT2_MUSA_MATE_LAUNCHER" && test -r "$CT2_MUSA_MATE_KERNEL"
```

**MLU**　前端传 False，后端由 CNNL 分派。下面的设置允许编码器融合，并允许符合条件的解码使用缓存 KV。请在启动 Python 前设置。

```bash
export DEVICE=mlu USE_FA=0
export CT2_MLU_COMPARE_CNNL_ENCODER_FA=1
export CT2_MLU_COMPARE_CNNL_DECODER_FA=1
export CT2_MLU_COMPARE_CNNL_CACHED_KV=1
```

使用 v1.0.1 wheel 或配套源码时，MLU 上的 FP16 Whisper 在 `beam_size=1` 且单次 `generate` 初始输入超过 64 条时，自注意力和交叉注意力均走普通 MLU 解码，编码器 FA 保持可用。已结束的样本退出后，同一次解码仍沿用原选择。实际输入不超过 64 条时，沿用上面的 CNNL 开关。后续音频窗口会重新判断。其他 beam 设置保持原有行为。

旧版 v1.0.0 wheel 不含这一自动选择逻辑。使用该 wheel 跑大批次，或希望所有批次只开编码器时，在上面的设置后执行以下命令。普通解码仍使用 MLU 和原有的 KV 缓存。

```bash
export CT2_MLU_COMPARE_CNNL_DECODER_FA=0
export CT2_MLU_COMPARE_CNNL_CACHED_KV=0
```

**昇腾**　前端传 False。encoder 只请求符合条件的编码器融合，all 还允许符合条件的单 token 增量解码。

```bash
export DEVICE=ascend USE_FA=0
export CT2_ASCEND_FUSED_ATTENTION=all
# 只开编码器时将上一行改成 export CT2_ASCEND_FUSED_ATTENTION=encoder
```

**海光**　只使用普通注意力。CT2_CUDA_ALLOW_FP16 控制精度。

```bash
export DEVICE=cuda USE_FA=0 CT2_CUDA_ALLOW_FP16=1
```

## 3. 转写并确认算子命中

DEVICE 和 USE_FA 是下方示例使用的变量。调用 CT2 原生接口时也可以将相同的 device、device_index、compute_type 和 flash_attention 参数传给 ctranslate2.models.Whisper。

```bash
python - <<'PY'
import os
import ctranslate2 as ct
from faster_whisper import WhisperModel

print(ct.__version__, ct.__file__)
model = WhisperModel(
    os.environ["MODEL"], device=os.environ["DEVICE"], device_index=0,
    compute_type="float16", flash_attention=os.environ["USE_FA"] == "1",
    cpu_threads=1, num_workers=1, local_files_only=True,
)
segments, info = model.transcribe(
    os.environ["AUDIO"], language="en", beam_size=1,
    temperature=0.0, vad_filter=False, condition_on_previous_text=False,
)
rows = list(segments)
print(model.model.device, model.model.compute_type, info.duration)
print(" ".join(s.text.strip() for s in rows))
if os.environ["DEVICE"] == "mlu":
    import ctypes
    from pathlib import Path
    lib = ctypes.CDLL(str(Path(ct.__file__).parent / "libctranslate2.so.4"))
    count = lib.ct2_mlu_compare_cnnl_fa_launches
    count.argtypes = [ctypes.c_int]
    count.restype = ctypes.c_uint64
    print("MLU encoder, decoder self, decoder cross", [count(k) for k in (1500, -1, 1)])
PY
```

用同一输入分别在开启和关闭状态运行。关闭时重新执行第 2 节的复位命令，保留正确的 DEVICE，海光保留 FP16 选项。MLU 和昇腾必须复位各自的 CT2 变量。

| 平台 | 建议检查的证据 |
| --- | --- |
| PPU 和 NVIDIA A800 | 在平台分析工具中核对 flash_fwd 内核 |
| MUSA | MATE launcher 与内核调用，检查文件路径及 libtvm_ffi.so 加载情况 |
| MLU | 计数依次为编码器、解码自注意力、解码交叉注意力。全关时三者均为 0。只开编码器时检查第一项是否增长。检查 v1.0.1 大批次时，比较每次 `generate` 前后的差值，避免混入预热和尾批。 |
| 昇腾 | CANN 跟踪中的 aclnnPromptFlashAttentionV3 与 aclnnIncreFlashAttentionV4 |
| 海光 | 确认普通注意力和 FP16 正常转写 |

通过上表中的内核名称或调用计数确认实际执行路径。有效长度掩码、头维度、布局与解码阶段会影响分派。
