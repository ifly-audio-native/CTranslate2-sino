# Whisper 用户指南

[English](guide.md) · [项目首页](../README.md)

可使用[依赖镜像](../docker/README.md)直接编译，或挂载 Release 的 wheel 做单卡冒烟。

## 1. 选择后端

以下命令从源码根目录用 Bash 执行。使用 Linux、CPython 3.10 和一张可见设备卡。每个平台使用独立环境。按[安装表](installation.md)准备 SDK、驱动和对应的 Python 设备名。NVIDIA 使用下方的 CUDA 编译步骤。

在 [v1.0.0 发布页](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) 下载附件。下面以 PPU 为例，假设已下载全部 13 个附件。只下载所选平台的文件时按[选择性校验步骤](installation.md#2-verify-and-install)操作。其他平台按表替换后端文件名。使用海光时保留配套声明文件并先执行 `export CT2_CUDA_ALLOW_FP16=1`。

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

`PLATFORM` 可选 `ppu`、`musa`、`mlu`、`npu`、`dcu`、`nvidia`。寒武纪设置 `DEVICE=mlu`，昇腾设置 `DEVICE=ascend`，其余四个平台设置 `DEVICE=cuda`。将目标卡映射为逻辑设备 0。

### NVIDIA A800

NVIDIA A800 使用 SM80 和 CUDA 13.0，从源码构建后端。另开终端，按[构建前提](build.md)准备 CMake、Ninja 和编译器。安装包中的五个后端 wheel 用于其他平台。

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

## 2. 准备模型与音频

七模型来源、转换命令和输入校验见[模型准备表](models.md)。已有本地 CT2 模型时，设置 `MODELS` 和 `JFK` 后即可使用。需要转换时，以下命令以 tiny 为例。建议在另一个装有 CT2 转换工具的环境中安装转换依赖。

```bash
set -e
export MODELS="$HOME/models"
export JFK="$HOME/audio/jfk.flac"
mkdir -p "$MODELS" "$(dirname "$JFK")"
python -m pip install "transformers[torch]>=4.45,<5"
ct2-transformers-converter --model openai/whisper-tiny --revision 169d4a4341b33bc18d8881c4b69c2e104e1cc0af --output_dir "$MODELS/tiny" \
  --quantization float16 --copy_files tokenizer.json preprocessor_config.json
```

功能测试使用指定版本的 faster-whisper JFK 音频。[测试文件清单](../scripts/build/assets.json)中记录了地址和摘要。离线运行前先在联网环境获取并核验音频。

```bash
curl -fsSL https://raw.githubusercontent.com/SYSTRAN/faster-whisper/9fa78645d7913ff9d94d0907a2156526b19b4556/tests/data/jfk.flac -o "$JFK"
echo "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715  $JFK" | sha256sum -c -
```

使用当前 main 的[测试工具](testing.md)也可以按清单下载和校验 JFK。选择这一方式时，执行下列命令代替上面的 curl 和校验命令。

```bash
python scripts/build/fetch_assets.py --group jfk
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
```

## 3. 运行转写

回到加速卡推理环境并设置相同的模型与音频路径。日常转写可以使用自己的英语录音，功能测试使用固定 JFK 音频。

```bash
export MODELS="$HOME/models"
export JFK="${JFK:-$HOME/audio/jfk.flac}"
export MODEL="$MODELS/tiny"
export AUDIO="$JFK"
python scripts/transcribe.py --model "$MODEL" --audio "$AUDIO" --device "$DEVICE" \
  --compute-type float16 --language en --with-timestamps
```

每行输出起点、终点和文本。传入 `--text-only` 可以只输出合并后的正文。[Python 示例](../README.md#python-api)展示如何访问各段。PPU、MUSA 准备好所需运行库后可加 `--flash-attention`。MLU、昇腾使用[专用环境变量](flash-attention.md)。海光 CT2 4.8.3 不支持 FlashAttention。

## 4. 验证安装

冒烟测试使用 `$MODELS/tiny`。集成测试需要以下七个子目录，每个目录放置 model.bin、tokenizer.json 和其他转换产物。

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

JSON 报告包含 `status`、`suite`、`environment` 和逐模型的 `models`。成功时退出码为 0。tiny 逐词比对 JFK，每个模型都检查非空输出、时间戳范围、设备及 FP16 精度。每次运行请使用新的报告文件名。

[测试数据、JSON 格式和脱敏示例](testing.md)

## 5. 开发与测试

功能脚本只需要安装配套前后端和依赖。原生测试需要先准备测试文件并配置 `BUILD_TESTS=ON`。Python 开发测试请单独准备 pytest 和 [python/tests/requirements.txt](../python/tests/requirements.txt) 中的依赖。转换模型和部分上游测试可能需要下载文件。数据集评测方法见[复现指南](../scripts/benchmark/README.md)。

```bash
python -m pytest python/tests/test_storage_view.py -q
python -m pytest faster-whisper/tests/test_utils.py -k test_available_models -q
```
