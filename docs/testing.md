# 测试与报告 · Tests and reports

[中文指南](guide_zh.md) · [English guide](guide.md) · [七模型准备](models.md) · [精度复现](benchmark.md)

在当前主分支的仓库根目录执行。下面的下载与校验工具随主分支提供，适用于 [v1.0.1 发布包](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.1)。只下载 wheel 时可直接通过 Python API 推理。

Run these commands from the current main checkout. The additional tools work with the v1.0.1 wheels. Check out the v1.0.1 tag to reproduce this build.

## 1. 准备资源 · Fetch fixtures

[资源清单](../scripts/build/assets.json)记录上游提交、文件名和 SHA256。默认只取 JFK。已有文件会先校验，内容不同会停止。下载失败时保留已有文件。资源和测试输出不提交 Git。

The default group contains just JFK. Use `--list` to inspect the pinned paths and hashes. Use `--check` offline to verify an existing copy. A mismatched file fails verification and is left in place.

| 组 · Group | 用途 · Purpose | 文件数 · Files |
|---|---|---:|
| `jfk` | 功能冒烟 / smoke recording | 1 |
| `native` | C++ 测试数据 / native fixtures | 21 |
| `frontend` | 前端音频，包含 JFK / frontend audio including JFK | 5 |
| `vad` | 打包前端所需的 VAD / VAD model for packaging | 1 |
| `all` | 以上去重合计 / unique files | 27 |

```bash
python scripts/build/fetch_assets.py --list --group all
python scripts/build/fetch_assets.py --group jfk
python scripts/build/fetch_assets.py --group jfk --check
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
```

离线迁移时，在联网设备指定 `--root "$STAGE"`，按原目录结构复制到测试机，再用 `--check`。原生测试需要先执行 `python scripts/build/fetch_assets.py --group native`，并按[构建说明](build.md)启用 BUILD_TESTS。集成测试的 Whisper 权重和 LibriSpeech 语料需要单独准备。

For an offline host, stage the selected group using `--root "$STAGE"` on a connected machine. Copy the relative paths unchanged and run `--check`. Prepare native fixtures and enable BUILD_TESTS before CTest. The manifest excludes the seven Whisper checkpoints and LibriSpeech.

## 2. 选择测试 · Run checks

| 入口 · Suite | 判定 · Criteria |
|---|---|
| env | 发行版本、设备数、运行库 / package versions, one visible device and library selection |
| smoke | tiny 转写 JFK，核对 22 个单词 / tiny transcript matches all 22 normalized words |
| integration | 七模型检查设备、FP16、非空和时间戳，包含 tiny 比对 / seven models with device, precision, text and timestamp checks, including tiny |

```bash
set -e
export PLATFORM=ppu
export MODELS="$HOME/models"
export JFK="$PWD/faster-whisper/tests/data/jfk.flac"
OUT="$(mktemp -d)"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite env --output "$OUT/env.json"
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite smoke \
  --models "$MODELS" --audio "$JFK" --output "$OUT/smoke.json"
# After preparing all seven models
python scripts/run_platform_tests.py --platform "$PLATFORM" --suite integration \
  --models "$MODELS" --audio "$JFK" --output "$OUT/integration.json"
```

脚本会关闭 FA，使用单卡、beam 1、温度 0。核验融合算子时独立执行 [FA 指南](flash-attention.md)。报告中的 7/7 只适用于当前功能检查。当前语料测评、原生测试和性能测试分别统计。

The runner disables FA and uses one accelerator, beam 1 and temperature 0. Check fused kernels separately. A seven-model pass does not certify every native operation or every dataset.

## 3. 报告结构 · JSON format

[JSON Schema v1](testing/summary.schema.json) · [PPU 脱敏集成示例](testing/integration.example.json)

每次使用新的输出文件名。终端以 `CT2_RESULT` 开头的行包含同一 JSON 内容。参数解析、文件写入或进程自身异常时可能没有报告，不能根据文件缺失判为通过。只有退出码 0 且 `status=PASS` 才表示对应层级通过。FAIL 可包含部分模型结果，`error` 需要在对外分享前检查和脱敏。

The schema covers the JSON written by the runner, including partial failures. Keep the original local. Before sharing, remove machine names, credentials, local paths and private inputs, especially from error messages. The example retains only the fields emitted by the runner. Schema validation checks the structure, not inference accuracy.

```bash
python3.10 -m venv .venv-test
. .venv-test/bin/activate
python -m pip install -r scripts/requirements-test.txt
python scripts/verify/report.py docs/testing/integration.example.json
python scripts/verify/report.py "$OUT"/{env,smoke,integration}.json
python -m unittest discover -s scripts/tests -p 'test_*.py' -v
```

最后一条命令不要求设备、网络或模型。它检查参数、设备映射、分包、错误处理和报告格式。CI 使用相同入口。硬件验收仍需在目标平台执行。

The final command runs without an accelerator, network or model files after installing the test dependencies. CI uses the same command. Run the device checks separately on the target machine.

## 4. Whisper 批量推理对照 · Whisper batch checks

本节适用于 v1.0.1 的源码与配套 wheel。海光沿用原厂后端，只应用统一前端的改动。前端与后端可分别回退，回退后继续指定同一加速设备。运行前按[各平台 FA 说明](flash-attention.md)选择注意力实现。

These changes are enabled by default on matching builds and inputs. They do not enable Flash Attention by themselves. Set overrides before starting a fresh Python process for each run.

| 组件 · Component | 默认行为 · Default | 对照设置 · Control |
|---|---|---|
| faster-whisper | 每个解码线程每 32 次 PyAV 音频解码全代回收一次，其余仅回收第 0 代。Predecoded arrays bypass this step. | `CT2_BATCH_GC=0` |
| CT2 | 对支持的设备和输入启用下述批量路径。Native NVIDIA and vendor DCU binaries keep their original kernels. | `CT2_WHISPER_BATCH_OPT=0` |
| 时间戳 · Timestamps | 昇腾、寒武纪、摩尔线程、平头哥使用设备批量归约。Applies to FP16 batches with more than one active row. | `CT2_WHISPER_BATCH_TIMESTAMPS=0` |
| KV 缓存 · KV cache | 贪心解码中以尾部活跃行填补已结束行，按原序返回结果。MLU always preserves the active row order. | `CT2_WHISPER_COMPACT_KV=0` |

昇腾需设置 `CT2_ASCEND_FUSED_ATTENTION=all` 才启用本节的原生优化，包括编码器 BSH 布局、设备精度转换及分阶段缓存。平头哥须在配置 CMake 时让 `CMAKE_CUDA_COMPILER` 或 `CUDAToolkit_ROOT` 路径包含 `/PPU_SDK/`。KV 优化限于兼容的 Whisper FP16 解码状态、每头 64 维、1500 帧，且无前缀、回调或附加注意力输出。未满足条件时走原设备路径。

Compare three runs on the same card with identical model, tokenizer, audio order and FA settings. Use the same audio decoder, 30-second windows, FP16 and beam size 1. Warm up separately and synchronize the device before stopping the timer. For the baseline disable both the frontend and the backend changes. For a frontend-only control disable just the backend changes. Leave all four overrides unset for the default run.

核验实际模型设备、编码器输出设备、精度、分批大小及空文本数。逐条对比转写文本、时间戳和 WER。吞吐按音频总秒数除以含解码、特征提取和推理的墙钟秒数计算，报告三轮中位数。单独采集 Profile，采集耗时不计入性能结果。长时间运行时另行观察进程内存和整卡显存。

## 5. Whisper small 的 PPU 和 MUSA 优化 · Device-specific checks

平头哥在 12 个头、每头 64 维的 FP16 注意力中采用专用分块。1500 帧编码器保留 128 列 K/V，查询行数改为 64。单步追加 KV 时，仅在无需多段合并、无局部窗口和额外掩码的条件下使用 32 × 128 分块。摩尔线程 MP31 复用原有 FP32 GEMM 暂存区，将输出转换与偏置、残差或 GELU 放到同一步，保留原 FP16 舍入顺序。两平台对符合条件的批量 80 维 Mel 特征在设备上转换精度。

These paths follow `CT2_WHISPER_BATCH_OPT` and the platform-specific build settings. Keep the same FA settings for both runs. On PPU, inspect the forward and incremental attention tiles in Asight. On MUSA, check the MATE encoder and projection kernels in Moore Perf System. Verify the loaded library hash before timing. Compare each transcript, token sequence, segment boundary and score on the benchmark set and a disjoint sample. An unchanged aggregate WER can conceal changed outputs.

### 摩尔线程单查询解码 · MP31 decoder attention

`MUSA_ARCH=31` 的构建在批量 Whisper small 贪心解码中使用单查询注意力内核。前提为 FP16 连续输入、64 维头和兼容步长。交叉注意力的缓存长度为 1500，自注意力长度为 1–224。预填充、多行查询及其他不匹配的输入继续调用 muBLAS。此路径沿用 `CT2_WHISPER_BATCH_OPT`。关闭该变量还会关闭此前的批量优化，单独比较解码器时请保留同一前端并使用变更前后的原生库。

For an operator check, use the same MP31 SDK and an idle S5000. From the repository root, compile the [standalone comparison](../tests/musa_whisper_attention.mu) and run it on a single visible device. It checks both attention products against muBLAS after FP16 conversion, including odd lengths and final tiles. For end-to-end checks, compare per-recording outputs, wall time without the profiler and device memory sampled at the same interval.

```bash
mcc -O3 -std=c++17 --cuda-gpu-arch=mp_31 -I. tests/musa_whisper_attention.mu \
  -lmublas -lmusart -o /tmp/ct2-musa-attention-check
/tmp/ct2-musa-attention-check
```

### 寒武纪的批量提示与 KV 缓存 · MLU590 batch checks

Whisper small 在符合条件的 FP16 批量输入上将 Mel 精度转换放到 MLU。贪心解码保留原有的活跃行顺序。两词因果提示中有效长度交替为 1 和 2 的行分别批量执行 CNNL Softmax，按原位置写回，再清零被屏蔽的列。交叉注意力仍用原 Gather 索引。随着批次缩小，下一次 Gather 可以复用上一次输入的存储。批量作用域内，16 MiB 以上大块采用更细的容量分档。

The prompt and allocation optimizations follow `CT2_WHISPER_BATCH_OPT`. The [MLU decoder FA decision](flash-attention.md) depends separately on the CNNL settings, FP16, beam size and the initial number of prompts in each Whisper generation call. Compare the same GPU, frontend, input order and allocator limit. Check segment scores, timestamps, per-recording token IDs and WER. Record CNDev physical memory separately from process RSS. Open the paired reports in CNPerf to compare the number of Softmax and copy calls in the B128 generation windows.

[独立 MLU 测试](../tests/mlu_whisper_softmax.cc)覆盖原位与非原位计算、不同长度掩码、普通和对数 Softmax，以及作用域退出后的恢复。使用匹配当前构建的头文件和库，在仅有一张可见 MLU 的环境执行。

```bash
g++ -std=c++17 -O2 -Isrc -I"$PREFIX/include" tests/mlu_whisper_softmax.cc \
  -L"$PREFIX/lib" -lctranslate2 -o /tmp/ct2-mlu-softmax
LD_LIBRARY_PATH="$PREFIX/lib:$LD_LIBRARY_PATH" /tmp/ct2-mlu-softmax
```

用 `WITH_MLU_FUSED_ATTENTION=ON` 构建后，运行[解码 FA 边界测试](../tests/mlu_whisper_attention.cc)。测试在只剩一条活跃输入时分别检查初始 B64 和 B65 的自注意力及交叉注意力，同时验证嵌套调用退出后恢复原有选择。

```bash
g++ -std=c++17 -O2 -Isrc -I"$PREFIX/include" tests/mlu_whisper_attention.cc \
  -L"$PREFIX/lib" -lctranslate2 -o /tmp/ct2-mlu-attention
LD_LIBRARY_PATH="$PREFIX/lib:$LD_LIBRARY_PATH" /tmp/ct2-mlu-attention
```

复测时固定 `beam_size=1`，逐次记录 `generate` 的实际输入数量和前后计数差。初始 B128 的两项解码 FA 增量均应为 0。用同一组开关验证 B64 仍能命中解码 FA，另跑一次全关作为对照。将预热和额外音频窗口分开统计。
