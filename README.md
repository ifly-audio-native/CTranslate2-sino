# CTranslate2-sino

[English](README_EN.md) · [项目版本 1.0.0](VERSION) · [下载 v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) · [选包与安装](docs/installation.md) · [准备模型与音频](docs/guide_zh.md#2-准备模型与音频) · [精度与复现](docs/benchmark.md) · [FlashAttention](docs/flash-attention.md)

使用同一个 Python 接口在六种加速卡上运行 Whisper 语音转写。仓库包含 [CTranslate2 4.9.3](https://github.com/OpenNMT/CTranslate2) 推理引擎和 [faster-whisper 1.2.1](https://github.com/SYSTRAN/faster-whisper) 前端。海光使用厂商提供的 CT2 4.8.3 后端。

## 移植验证团队

本仓库的多平台移植与验证由**科大讯飞音频国产化项目组**（iFLYTEK Audio Project Team）负责。

- 适配 CTranslate2 在平头哥、摩尔线程、寒武纪和昇腾平台上的计算后端，集成海光厂商提供的 HIP 后端。
- 集成 faster-whisper 前端，统一设备选择、转写和分段时间戳接口，维护各平台的编译脚本、wheel 和使用文档。
- 在五个国产平台及 NVIDIA A800 上验证七个 Whisper 模型的单卡 FP16 转写，核对文本与时间戳，并在支持的平台上验证 FlashAttention 执行路径。

上游代码的版权归 SYSTRAN、OpenNMT、摩尔线程及各自贡献者所有，详见[上游与许可证](#上游与许可证)。

## 支持平台

**首次使用时，先在下表找到设备。** 五个国产平台从 [Release](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) 下载一个后端 wheel、共享前端 wheel 和 `SHA256SUMS`。海光还需保留配套的 `LICENSE-NOTICE.md`。NVIDIA A800 按[源码构建步骤](docs/guide_zh.md#nvidia-a800)安装。

`--platform` 用于选择测试环境，`device` 是传给 Python 和转写命令的设备名。多种后端使用 `cuda`，安装时按平台选择 wheel。每个环境只安装一个后端。

| 平台与设备 | --platform | device | CT2 版本与安装方式 | 注意力实现 |
|---|---|---|---|---|
| 平头哥 ZW810E | `ppu` | `cuda` | 4.9.3+ppu.1.0.0 (wheel) | FA2 |
| 摩尔线程 S5000 | `musa` | `cuda` | 4.9.3+musa.1.0.0 (wheel) | MATE |
| 寒武纪 MLU590-M9 | `mlu` | `mlu` | 4.9.3+mlu.1.0.0 (wheel) | CNNL |
| 昇腾 910B3 | `npu` | `ascend` | 4.9.3+ascend.1.0.0 (wheel) | CANN |
| 海光 BW1000 | `dcu` | `cuda` | 4.8.3+hygon.1.0.0 (wheel) | 标准注意力，不支持 FA |
| NVIDIA A800 | `nvidia` | `cuda` | 4.9.3 (源码构建) | FA2 |

五个后端的完整文件名见[安装表](docs/installation.md)。NVIDIA 使用[源码构建步骤](docs/guide_zh.md#nvidia-a800)。海光使用的厂商版本不支持 FlashAttention，设置 `CT2_CUDA_ALLOW_FP16=1` 启用 FP16。

### 寒武纪 MLU590

在 MLU590-M9 上使用 `device="mlu"` 和 `compute_type="float16"`。启用 CNNL 融合注意力时，前端保持 `flash_attention=False`，在进程启动前设置[后端环境变量](docs/flash-attention.md)。昇腾同样通过后端开关选择融合路径。

## 安装

仅通过 wheel 使用 Python API 时无需编译子模块。以下示例还会运行仓库内的测试脚本，因此先克隆当前主分支。需要与首次发行完全相同的源码时，另行检出 `v1.0.0`。

```bash
git clone https://github.com/ifly-audio-native/CTranslate2-sino.git
cd CTranslate2-sino
```

在 Linux 上准备对应驱动和 SDK。以下示例从源码根目录执行，演示如何安装平头哥后端。先将两个 wheel 和 `SHA256SUMS` 放入 `$HOME/ct2-wheels`，并只暴露一张设备卡。其他平台按安装表准备文件，并修改 `PLATFORM` 和 `DEVICE`。以下命令使用 Bash。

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

如需从源码构建，先运行 `git submodule update --init --recursive`，再按[编译指南](docs/build.md)选择后端。`bash scripts/build/frontend.sh` 构建通用前端。开发测试依赖和模型转换步骤见[用户指南](docs/guide_zh.md)。

## 使用

先按[中文用户指南](docs/guide_zh.md#2-准备模型与音频)准备 tiny 和 JFK 示例音频。将 `MODEL` 指向含 `model.bin` 和 `tokenizer.json` 的本地 CT2 模型目录，`AUDIO` 指向英语音频。示例使用逻辑设备 0。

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

### 命令行

```bash
python scripts/transcribe.py --model "$MODEL" --audio "$AUDIO" \
  --device "$DEVICE" --language en --with-timestamps
```

命令默认将转写内容写到标准输出。使用 `--text-only` 仅输出合并后的正文。

## 测试镜像与运行环境

**计划使用的依赖镜像归档名**（文件待上传）

| 平台 | 镜像归档名 |
|---|---|
| 昇腾 910B3 | `ct2-ascend-910b-py310_v1.0.0-arm64.tar` |
| 海光 BW1000 | `ct2-hygon-bw1000-py310_v1.0.0-amd64.tar` |
| 寒武纪 MLU590-M9 | `ct2-mlu-mlu590-py310_v1.0.0-amd64.tar` |
| 摩尔线程 S5000 | `ct2-mtt-s5000-py310_v1.0.0-amd64.tar` |
| 平头哥 ZW810E | `ct2-t-head-zw810e-py310_v1.0.0-amd64.tar` |

以下是实机验证的环境组合。使用对应厂商的 SDK 基础镜像或同版本环境。镜像中的 Python 依赖、设备映射和离线构建步骤见[容器指南](docker/README.md)。

| 平台与设备 | 架构 | Python | 驱动 | SDK 或算子库 |
|---|---|---|---|---|
| 平头哥 ZW810E | amd64 | 3.10.13 | 1.4.1-816bc0 | PPU SDK 1.5.0-c4d23a |
| 摩尔线程 S5000 | amd64 | 3.10.12 | 3.3.6-server | MUSA 4.3.6 |
| 寒武纪 MLU590-M9 | amd64 | 3.10.12 | 6.2.11 | CNRT 7.5.0 / CNNL 2.2.1 |
| 昇腾 910B3 | arm64 | 3.10.12 | 26.0.rc1 | CANN 8.5.0 |
| 海光 BW1000 | amd64 | 3.10.16 | 6.3.16-V1.1.0a | DTK 26.04.rc4 |
| NVIDIA A800 | amd64 | 3.10.12 | 580.65.06 | CUDA 13.0 · SM80 |

## 测试

### 移植验证策略

各平台共用同一条英语 JFK 音频。功能通过要求安装版本匹配、只识别到一张目标卡、在指定设备执行 FP16 推理，且七个模型均返回非空文本和有效时间戳。额外对 tiny 的转写逐词核对。测试使用 `temperature=0`、`beam_size=1`，关闭 VAD 与 FA。

### 原生测试框架

C++ 引擎使用 GoogleTest 和 CTest，Python 绑定及前端使用 pytest。设备测试入口为 [scripts/run_platform_tests.py](scripts/run_platform_tests.py)。按[测试说明](docs/testing.md)准备好测试数据并以 `BUILD_TESTS=ON` 配置 `build-test` 后执行原生测试。

```bash
cmake --build build-test --target ctranslate2_test
ctest --test-dir build-test --output-on-failure --no-tests=error
```

| 测试层级 | 检查内容 | 需要本地模型 |
|---|---|---|
| `env` | 包版本、设备枚举及运行库 | 否 |
| `smoke` | tiny 转写及 JFK 参考文本比对 | 是 |
| `integration` | 七个模型逐一转写并检查设备、精度和时间戳，包含 tiny 检查 | 是 |

### 使用镜像执行测试

已有本地依赖镜像时，直接挂载已发布的 wheel 跑 tiny。下例使用摩尔线程的本地镜像，其他平台的标签、离线导入、拉取、设备映射和源码编译见[容器指南](docker/README.md)。模型先按[模型准备表](docs/models.md)放入 `$HOME/models/tiny`。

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

### 分层执行

在已安装 wheel 的虚拟环境内运行。按[用户指南](docs/guide_zh.md)准备 JFK 文件和七个模型目录。测试按本地文件运行，结果写入新建目录中的 JSON。环境检查通过后，可选择单模型或全模型测试。

```bash
export MODELS="$HOME/models"
export JFK="${JFK:-$HOME/audio/jfk.flac}"
export OUT="$(mktemp -d)"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite smoke \
  --models "$MODELS" --audio "$JFK" --output "$OUT/smoke.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite integration \
  --models "$MODELS" --audio "$JFK" --output "$OUT/integration.json"
```

### 平台功能测试结果

2026-12-21 在六个平台上分别完成单卡 FP16 功能测试。每个模型转写同一条 JFK 录音。7/7 表示七个模型均通过，其中 `tiny` 还逐词核对了参考文本。

| 设备 | 环境检查 | tiny 转写 | 七模型集成 | 分段时间戳 |
|---|---|---|---|---|
| 平头哥 ZW810E | 通过 | 通过 | 7/7 | 通过 |
| 摩尔线程 S5000 | 通过 | 通过 | 7/7 | 通过 |
| 寒武纪 MLU590-M9 | 通过 | 通过 | 7/7 | 通过 |
| 昇腾 910B3 | 通过 | 通过 | 7/7 | 通过 |
| 海光 BW1000 | 通过 | 通过 | 7/7 | 通过 |
| NVIDIA A800 | 通过 | 通过 | 7/7 | 通过 |

覆盖模型为 `tiny`、`tiny.en`、`base.en`、`small`、`small.en`、`distil-large-v3.5-ct2`、`large-v3`。详细验证命令和结果字段见[用户指南](docs/guide_zh.md)。更多资料见[文档目录](docs/README.md)。

#### LibriSpeech 词错误率对比（WER）

五个国产平台的 WER 取自 [v1.0.0 验收报告](docs/benchmark.md#4-word-error-rate)，NVIDIA A800 基准取自 CTranslate2 4.9.3 全量复测。两个分卷均按单条音频转写，`beam_size=5`，关闭 FlashAttention。

WER 越低越好。括号内为相对 A800 的变化，按表中保留三位小数的 WER 计算。公式为 `(平台 WER − A800 WER) / A800 WER × 100%`，负值表示该平台的 WER 更低。

本表中的 `distil-large-v3.5` 对应仓库模型 `distil-large-v3.5-ct2`。注意 `tiny` 和 `large-v3` 在部分平台使用了[不同的分词器](docs/benchmark.md#2-models-and-datasets)。

**TEST_CLEAN**

| Whisper 模型 | 英伟达<br>A800 | 华为昇腾<br>910B | 寒武纪<br>MLU590 | 摩尔线程<br>S5000 | 平头哥<br>PPU | 海光<br>BW1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 7.231% | 7.237%<br>(+0.08%) | 7.249%<br>(+0.25%) | 7.249%<br>(+0.25%) | 7.249%<br>(+0.25%) | 7.250%<br>(+0.26%) |
| `tiny.en` | 6.349% | 6.360%<br>(+0.17%) | 6.362%<br>(+0.20%) | 6.339%<br>(-0.16%) | 6.052%<br>(-4.68%) | 6.035%<br>(-4.95%) |
| `base.en` | 4.774% | 4.759%<br>(-0.31%) | 4.768%<br>(-0.13%) | 4.778%<br>(+0.08%) | 4.770%<br>(-0.08%) | 4.782%<br>(+0.17%) |
| `small` | 3.852% | 3.855%<br>(+0.08%) | 3.872%<br>(+0.52%) | 3.861%<br>(+0.23%) | 3.844%<br>(-0.21%) | 3.852%<br>(0.00%) |
| `small.en` | 3.745% | 3.745%<br>(0.00%) | 3.737%<br>(-0.21%) | 3.745%<br>(0.00%) | 3.739%<br>(-0.16%) | 3.745%<br>(0.00%) |
| `distil-large-v3.5` | 2.954% | 2.942%<br>(-0.41%) | 2.954%<br>(0.00%) | 2.960%<br>(+0.20%) | 2.960%<br>(+0.20%) | 2.956%<br>(+0.07%) |
| `large-v3` | 3.140% | 3.140%<br>(0.00%) | 3.150%<br>(+0.32%) | 3.142%<br>(+0.06%) | 3.146%<br>(+0.19%) | 3.146%<br>(+0.19%) |

**TEST_OTHER**

| Whisper 模型 | 英伟达<br>A800 | 华为昇腾<br>910B | 寒武纪<br>MLU590 | 摩尔线程<br>S5000 | 平头哥<br>PPU | 海光<br>BW1000 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 15.542% | 15.588%<br>(+0.30%) | 15.536%<br>(-0.04%) | 15.553%<br>(+0.07%) | 15.549%<br>(+0.05%) | 15.551%<br>(+0.06%) |
| `tiny.en` | 14.441% | 14.458%<br>(+0.12%) | 14.426%<br>(-0.10%) | 14.443%<br>(+0.01%) | 14.432%<br>(-0.06%) | 14.428%<br>(-0.09%) |
| `base.en` | 10.899% | 10.920%<br>(+0.19%) | 10.922%<br>(+0.21%) | 10.892%<br>(-0.06%) | 10.895%<br>(-0.04%) | 10.888%<br>(-0.10%) |
| `small` | 7.841% | 7.839%<br>(-0.03%) | 7.839%<br>(-0.03%) | 7.823%<br>(-0.23%) | 7.837%<br>(-0.05%) | 7.848%<br>(+0.09%) |
| `small.en` | 7.321% | 7.327%<br>(+0.08%) | 7.319%<br>(-0.03%) | 7.317%<br>(-0.05%) | 7.319%<br>(-0.03%) | 7.315%<br>(-0.08%) |
| `distil-large-v3.5` | 5.554% | 5.537%<br>(-0.31%) | 5.558%<br>(+0.07%) | 5.556%<br>(+0.04%) | 5.554%<br>(0.00%) | 5.550%<br>(-0.07%) |
| `large-v3` | 4.856% | 4.864%<br>(+0.16%) | 4.866%<br>(+0.21%) | 4.874%<br>(+0.37%) | 4.851%<br>(-0.10%) | 4.858%<br>(+0.04%) |

## 已知限制与测试范围

- 功能测试的 7/7 只统计 JFK 录音用例。LibriSpeech 的 WER 按整个分卷的参考词数计算。
- 海光 BW1000 使用厂商 4.8.3 后端，不支持 FA。large-v3 建议先用已验证的 B1 或 B32。更大的批次可能出现显存不足或空文本。批量集成时请逐条检查输出。
- 摩尔线程 MATE 只覆盖编码器自注意力。当前验证范围为单卡 FP16、温度 0 的语音转写，未覆盖全部量化和随机采样路径。
- 对长录音按 30 秒分窗时，tiny 在极短的末尾窗口可能达到生成长度上限。请检查最后一段的文本和时间戳。
- 问题反馈请附[脱敏测试摘要](docs/testing.md)和构建信息。潜在安全问题请走[私密反馈流程](SECURITY.md)。

## 主要兼容改动

- 保留 `ctranslate2`、`faster_whisper` 导入名和 CT2 模型格式。上层通过同一个 `WhisperModel` 接口选择设备。
- 平头哥使用 CUDA 兼容运行时。摩尔线程通过 muBLAS 和 MATE 执行计算。寒武纪接入 CNNL 并支持 FP16 Dense 分块。昇腾使用 AscendCL 和 ACLNN。海光集成厂商 HIP 后端。
- 前端为自动 token 抑制保留结束标记，提供统一的音频解码、分段时间戳和转写接口。

## 上游与许可证

- CTranslate2 4.9.3 · [上游说明](README_UPSTREAM.md) · [许可证](LICENSE)
- faster-whisper 1.2.1 · [上游说明](faster-whisper/README_UPSTREAM.md) · [许可证](faster-whisper/LICENSE)
- [项目署名](NOTICE) · [第三方声明](THIRD_PARTY_NOTICES.md) · [变更记录](CHANGELOG.md) · [贡献指南](CONTRIBUTING.md)
- 模型权重和 tokenizer 的使用遵循各自模型卡和许可。海光 wheel 随附独立许可说明。
