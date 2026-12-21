# 七模型准备与校验 · Model inputs

[中文用户指南](guide_zh.md) · [English guide](guide.md) · [测试与报告](testing.md) · [输入指纹](input-hashes.json)

冒烟测试只需 tiny。集成测试按下表顺序加载七个本地目录。模型权重由用户按各模型卡的许可准备。已有转换好的 CT2 模型可以直接使用，保留同一次转换生成的配置、词表和 tokenizer。

Smoke tests need only tiny. Integration tests load the seven directories below in order. Check the terms on each model card. Keep the tokenizer, vocabulary and configuration from the same conversion as the weights.

| 本地目录 · Directory | 模型来源 · Checkpoint | 准备方式 · Preparation |
|---|---|---|
| `tiny` | [openai/whisper-tiny](https://huggingface.co/openai/whisper-tiny) | 转换 / convert |
| `tiny.en` | [openai/whisper-tiny.en](https://huggingface.co/openai/whisper-tiny.en) | 转换 / convert |
| `base.en` | [openai/whisper-base.en](https://huggingface.co/openai/whisper-base.en) | 转换 / convert |
| `small` | [openai/whisper-small](https://huggingface.co/openai/whisper-small) | 转换 / convert |
| `small.en` | [openai/whisper-small.en](https://huggingface.co/openai/whisper-small.en) | 转换 / convert |
| `distil-large-v3.5-ct2` | [distil-whisper/distil-large-v3.5-ct2](https://huggingface.co/distil-whisper/distil-large-v3.5-ct2) | 获取完整 CT2 快照 / download CT2 snapshot |
| `large-v3` | [openai/whisper-large-v3](https://huggingface.co/openai/whisper-large-v3) | 转换 / convert |

[模型版本清单](model-sources.json)固定功能示例使用的上游提交。转换工具版本及浮点环境可能影响输出文件。The [revision list](model-sources.json) pins the example checkpoints.

## 准备输入 · Prepare inputs

以下命令用于功能验证，在独立转换环境执行。只跑 smoke 时把循环列表缩减为 tiny，并跳过 distil 下载。勿覆盖已保存的基准模型。记录所用的模型版本和转换参数，完成后将目录复制到离线机器。

Run this in a separate conversion environment and use a fresh output directory. For smoke only, convert tiny and skip the distil download. Record model revisions and conversion options before transferring the directories to the offline host.

```bash
set -e
export MODELS="$HOME/models"
mkdir -p "$MODELS"
python3.10 -m venv .venv-convert
. .venv-convert/bin/activate
python -m pip install "ctranslate2==4.9.3" "transformers[torch]>=4.45,<5" "huggingface_hub>=0.26,<1"
for name in tiny tiny.en base.en small small.en large-v3
do
  test ! -e "$MODELS/$name" || { echo "Already exists: $name" >&2; exit 1; }
  rev=$(python -c 'import json,sys; print(json.load(open("docs/model-sources.json"))[sys.argv[1]]["revision"])' "$name")
  ct2-transformers-converter --model "openai/whisper-$name" --revision "$rev" \
    --output_dir "$MODELS/$name" --quantization float16 \
    --copy_files tokenizer.json preprocessor_config.json
done
python - <<'PY'
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

dest = Path(os.environ["MODELS"]) / "distil-large-v3.5-ct2"
if dest.exists():
    raise SystemExit(f"Already exists: {dest}")
item = json.loads(Path("docs/model-sources.json").read_text())["distil-large-v3.5-ct2"]
snapshot_download(item["source"], revision=item["revision"], local_dir=dest)
PY
deactivate
```

## 对照基准 · Compare with reference inputs

功能验证只检查能否按预期执行。重新转换的文件可能与原评测不同。比较公开精度时，先在仓库根目录运行以下检查，确认当前平台的文件和摘要匹配。用 `--model tiny` 可只检查一个模型。

The model cards above provide inputs for functional checks. A fresh conversion can differ from the exact benchmark snapshot. To compare published accuracy, verify the files listed for the selected platform. Use `--model tiny` to inspect one model.

```bash
python scripts/verify/models.py "$PLATFORM" "$MODELS"
```

`PLATFORM` 可选 `ppu`、`musa`、`mlu`、`npu`、`dcu`。tiny 与 large-v3 有两套 tokenizer，PPU 和 MUSA 一组，MLU、NPU 和 DCU 一组。NVIDIA 的源码功能验证不要求使用这五个平台的基准指纹。发现差异时应记录为自备输入，勿改动指纹文件以通过检查。

Select a reference set from the five platforms above. For tiny and large-v3, PPU and MUSA share one tokenizer group, and MLU, NPU and DCU share the other. NVIDIA source checks do not require a reference set. Report mismatches as different inputs and keep the original manifest intact.
