# CT2 依赖镜像 · Dependency images

[中文首页](../README.md) · [English](../README_EN.md) · [选包](../docs/installation.md) · [源码编译](../docs/build.md) · [FA](../docs/flash-attention.md)

**只想确认能跑通**，按第 1、2 节操作，默认只用 tiny 转写一份 JFK 录音。开发者需要修改引擎时再看第 3 节。依赖镜像提供厂商 SDK、工具链和第三方库，源码、发布 wheel、模型及音频分别管理。镜像版本和 CT2 项目版本独立。

For a quick check, use the matching dependency image and the two release wheels. The default smoke test transcribes one recording with tiny. For development, use the same SDK environment and a writable copy of the source.

## 1. 选择镜像 · Choose an image

| 平台 | 公开镜像地址 · Public image reference | SDK |
|---|---|---|
| `npu` · 昇腾 910B3 | `open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-ascend-910b-py310:v1.0.0-arm64` | [AscendHub / CANN 8.5.0](https://www.hiascend.com/developer/ascendhub) |
| `dcu` · 海光 BW1000 | `open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-hygon-bw1000-py310:v1.0.0-amd64` | [光合 DTK 26.04.rc4](https://developer.sourcefind.cn/dtk) |
| `mlu` · MLU590-M9 | `open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-mlu-mlu590-py310:v1.0.0-amd64` | [寒武纪 Neuware](https://www.cambricon.com/) |
| `musa` · MTT S5000 | `open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-mtt-s5000-py310:v1.0.0-amd64` | [MUSA SDK 4.3.6](https://developer.mthreads.com/resources/musa-sdk) |
| `ppu` · PPU ZW810E | `open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-t-head-zw810e-py310:v1.0.0-amd64` | [PPU SDK 1.5.0](https://help.aliyun.com/zh/pai/pai-ppu-official-image-introduction) |

NVIDIA A800 · [CUDA 源码构建](../docs/guide.md#nvidia-a800) · [CUDA 13.0](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/cuda) · [容器运行时](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/docker-specialized.html)

## 2. 单卡冒烟 · Smoke test

在 Linux 宿主机的当前 main 根目录执行。下例使用已拉取的摩尔线程镜像。宿主机准备好设备驱动和容器运行时。先从 [v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) 下载本平台的后端、共享前端和 `SHA256SUMS`，海光还需配套的独立许可声明。按[模型准备表](../docs/models.md)准备 `$MODELS/tiny`。NVIDIA 使用[自行编译的环境](../docs/guide_zh.md#nvidia-a800)，不挂载厂商 wheel。

Run from the main checkout on the host. The example assumes the Moore Threads image is already available locally. Use absolute paths. The [launcher](run.sh) mounts the scripts, wheels and inputs read-only, disables networking, and installs the verified pair into a temporary directory. NVIDIA uses an image with its source build already installed. Select a free card and check its mapping before running.

```bash
set -e
export PLATFORM=musa
export CT2_IMAGE=open-audio-native-registry.cn-beijing.cr.aliyuncs.com/hy_cnport/ct2-mtt-s5000-py310:v1.0.0-amd64
export WHEELS="$HOME/ct2-wheels"
export MODELS="$HOME/models"
export CARD=0
python3 scripts/build/fetch_assets.py --group jfk
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
# For DCU only, set RENDER to the node associated with the selected card.
# export RENDER=/dev/dri/renderD128
DRY_RUN=1 bash docker/run.sh "$PLATFORM" smoke
bash docker/run.sh "$PLATFORM" smoke
```

出现 `tiny PASS` 和 `CT2_RESULT` 中的 `"status": "PASS"` 且退出码为 0 即完成。报告检查单卡可见、匹配的包、实际加载的设备库、FP16、JFK 参考文本和分段时间戳。只做环境检查可运行 `bash docker/run.sh "$PLATFORM" env`。该入口关闭 FA。需要单独验证时见 [FA 指南](../docs/flash-attention.md)。

| PLATFORM | 设备选择和依赖 |
|---|---|
| `musa` | 指定 `CARD`，通过 mthreads 运行时和 MTHREADS_VISIBLE_DEVICES 隔离，容器逻辑设备为 0。MATE 需要 launcher、内核文件和 TVM-FFI。 |
| `mlu` | 映射所选卡的 cambricon_dev、cambricon_ipcm 及 cambricon_ctl，保留 Neuware 和镜像内 Python 依赖。 |
| `npu` | 映射 davinci 设备和管理节点，挂载驱动、DCMI 和安装信息。镜像内启用 CANN，对单卡使用逻辑 0。 |
| `dcu` | 根据 PCI 地址选择 `RENDER`，可先运行 `ls -l /dev/dri/by-path/`。传入 KFD 和单一 render 节点，使用镜像内已有的非特权用户。实际设备由 RENDER 决定。确保容器用户能读取挂载的脚本、wheel、模型和 JFK。脚本只给新下载的公开 JFK 设置 0644，已有文件权限不变。 |
| `ppu` | 映射 `/dev/alixpu`、`/dev/alixpu_ctl` 和选定的 `/dev/alixpu_ppuN`。 |
| `nvidia` | 安装 NVIDIA Container Toolkit，使用 `--gpus device=N` 选择设备。 |

默认使用镜像预装的第三方包。其他基础镜像若缺依赖，可以设置 `WHEELHOUSE` 为宿主机上离线依赖目录的绝对路径，包含对应架构和 Python 3.10 的依赖 wheel 及其传递依赖。主要包括 NumPy、PyYAML、av、tokenizers、huggingface-hub、onnxruntime 和 tqdm。不要把多种后端装进同一解释器。预装旧版 CT2 的镜像也会优先加载临时安装目录。运行库路径不符会使检查失败。

## 3. 镜像内编译 · Build from source

不需要每次源码变化都重建依赖镜像。先在联网环境恢复七个子模块和前端 VAD 文件。用干净的源码副本，编译目录放在仓库之外。只挂载已跟踪文件、已初始化的子模块和 VAD，脚本构建时在可写副本上操作。

Use the dependency image as a build environment. Initialize submodules and stage VAD before disconnecting. The following example uses a clean checkout, copies tracked files and initialized submodules to a temporary build context and keeps generated wheels outside the checkout.

```bash
set -euo pipefail
git submodule update --init --recursive
python3 scripts/build/fetch_assets.py --group vad
export CT2_WORK="$(mktemp -d)"
mkdir "$CT2_WORK/src" "$CT2_WORK/build"
git ls-files --recurse-submodules -z | tar -cf - --null -T - | tar -xf - -C "$CT2_WORK/src"
asset=faster-whisper/faster_whisper/assets/silero_vad_v6.onnx
mkdir -p "$CT2_WORK/src/$(dirname "$asset")"
cp "$asset" "$CT2_WORK/src/$asset"
"${ENGINE:-docker}" run --rm -it --pull=never --network none \
  --user "$(id -u):$(id -g)" -e HOME=/tmp --tmpfs /tmp:rw,exec,nosuid,nodev,mode=1777 \
  --mount "type=bind,src=$CT2_WORK/src,dst=/src,readonly" \
  --mount "type=bind,src=$CT2_WORK/build,dst=/build" \
  --workdir /build --entrypoint /bin/bash "$CT2_IMAGE"
```

在容器内执行以下命令，编译前按平台加载 SDK 环境。镜像需要 CMake、C++17 编译器、Python 3.10 开发文件、setuptools、wheel、pybind11 2.13.6 及对应的厂商构建依赖。只需运行当前平台的构建段。若系统已有受限目录，使用可写的新构建目录。

```bash
set -e
mkdir -p /build/checkout
cp -R /src/. /build/checkout/
cd /build/checkout
bash scripts/build/frontend.sh
```

| 平台 | 容器内后续步骤 |
|---|---|
| PPU | 按 [PPU 构建说明](../docs/build.md#4-ppu)准备 MKL 和工具链，执行 `bash scripts/build/ppu.sh`。 |
| MUSA | 按 [MUSA 构建说明](../docs/build.md#5-musa)编译安装，再执行 `python3.10 scripts/build/backend.py musa install-musa`。 |
| MLU | 按 [MLU 构建说明](../docs/build.md#6-mlu)编译安装，再执行 `python3.10 scripts/build/backend.py mlu install-mlu`。 |
| NPU | 按 [Ascend 构建说明](../docs/build.md#7-npu-ascend)编译安装，再执行 `python3.10 scripts/build/backend.py ascend install-ascend`。 |
| DCU | 可编译共享前端。后端沿用[厂商 CT2 4.8.3](../docs/build.md#8-dcu)，直接使用 Release 的海光 wheel 和声明。 |
| NVIDIA | 按 [CUDA 构建指南](../docs/guide.md#nvidia-a800)在具备 CUDA 13 的开发环境单独编译。离线时提前准备 Python 构建依赖。 |

退出容器后，前端 wheel 位于 `$CT2_WORK/build/checkout/faster-whisper/dist/`。四种原生后端 wheel 输出到 `$CT2_WORK/build/checkout/dist/`，详见[打包说明](../docs/build.md#9-python-packaging)。自编译制品需单独记录哈希，不能沿用 Release 的 SHA256SUMS。验证自编译结果时按[安装说明](../docs/installation.md)在独立环境中安装本地包，再运行 `scripts/run_platform_tests.py`。

## 4. 可选的本地镜像 · Optional local image

以下示例适用于第 1 节选用的 MUSA 环境。若希望将已校验的发布包封装到本地测试镜像，可使用 [Dockerfile](Dockerfile)。此方式要求 BASE 中 Python 依赖完整并且 `python3.10 -m pip check` 通过。基础环境有依赖冲突时，优先用第 2 节临时安装方式。

```bash
set -euo pipefail
export BASE="$CT2_IMAGE"
BACKEND=ctranslate2-4.9.3+musa.1.0.0-cp310-cp310-linux_x86_64.whl
FRONTEND=faster_whisper-1.2.1+sino.1.0.0-py3-none-any.whl
python3 scripts/release/verify_pair.py musa "$WHEELS"
context="$(mktemp -d)"
cp "$WHEELS/$BACKEND" "$WHEELS/$FRONTEND" "$context/"
docker build --network=none -t ct2-local:musa-v1.0.0 -f docker/Dockerfile \
  --build-arg BASE="$BASE" --build-arg BACKEND="$BACKEND" \
  --build-arg BACKEND_SHA256="$(awk -v f="$BACKEND" '$2==f {print $1}' "$WHEELS/SHA256SUMS")" \
  --build-arg FRONTEND_SHA256="$(awk -v f="$FRONTEND" '$2==f {print $1}' "$WHEELS/SHA256SUMS")" \
  "$context"
```
