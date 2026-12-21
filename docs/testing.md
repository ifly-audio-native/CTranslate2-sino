# 测试与报告 · Tests and reports

[中文指南](guide_zh.md) · [English guide](guide.md) · [七模型准备](models.md) · [精度复现](benchmark.md)

在当前主分支的仓库根目录执行。下面的下载与校验工具随主分支提供，适用于 [v1.0.0 发布包](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0)。只下载 wheel 时可直接通过 Python API 推理。

Run these commands from the current main checkout. The additional tools work with the v1.0.0 wheels. For an exact copy of the original source, use the v1.0.0 tag.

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
