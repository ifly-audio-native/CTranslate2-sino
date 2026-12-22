# Versions and packages

The project version identifies the combined source tree. CTranslate2 and faster-whisper retain separate upstream package versions. The current release is [v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0).

| Component | Version | How to select it |
| --- | --- | --- |
| CTranslate2 | 4.9.3 | Choose exactly one matching build for PPU, MUSA, MLU or Ascend |
| Hygon CTranslate2 | 4.8.3 | Vendor HIP backend for BW1000 |
| faster-whisper | 1.2.1 | Use the shared sino.1.0.0 frontend with one backend |

The wheel version carries the platform and the project version as a local version label, for example `4.9.3+ppu.1.0.0`. The local version distinguishes accelerators that share a Python ABI and machine architecture. The `linux_*` platform tag means the wheel is built for one device stack and installed from an explicit filename, not resolved from an index. Select by the [platform table](installation.md) and verify the exact filenames against the accompanying SHA256SUMS before installing.

A source checkout contains the engine, Python bindings, frontend and validation scripts. The backend wheels include the native CT2 library. Install the vendor runtime and drivers separately and supply converted model files. The DCU backend is provided by the vendor as a 4.8.3 binary.

## 项目版本与 wheel 版本

从仓库根目录运行以下命令。第一条读取项目版本，第二条检查给定的标签名是否匹配，最后一条查询当前环境中已安装的两个包。

```bash
python3 scripts/project_version.py
python3 scripts/project_version.py --check-tag v1.0.0
python3 - <<'PY'
from importlib.metadata import version
print(version("ctranslate2"), version("faster-whisper"))
PY
```

主分支的 [VERSION](../VERSION) 保存项目版本 `1.0.0`。GitHub 发布时使用标签 `v1.0.0` 和标题 `CTranslate2-sino v1.0.0`。修改文件不会自动创建标签、发布 Release 或替换附件。海光沿用厂商提供的原始文件名和配套许可声明，其他平台和前端按项目版本构建。

| 组件 | 构建入口 | 本次 wheel 版本 |
| --- | --- | --- |
| MLU、MUSA、昇腾 | [backend.py](../scripts/build/backend.py) | `4.9.3+mlu.1.0.0`、`4.9.3+musa.1.0.0`、`4.9.3+ascend.1.0.0` |
| 平头哥 | [ppu.sh](../scripts/build/ppu.sh) | `4.9.3+ppu.1.0.0` |
| faster-whisper | [frontend.sh](../scripts/build/frontend.sh) | `1.2.1+sino.1.0.0` |
| 海光 | 厂商提供，保留原包和独立许可声明 | `4.8.3+hygon.1.0.0` |

前三行的脚本用 [project_version.py](../scripts/project_version.py) 读取项目版本，再将平台标识和版本写入 `CT2_LOCAL_VERSION`。[后端 setup.py](../python/setup.py) 和 [前端 setup.py](../faster-whisper/setup.py) 将它拼接到上游版本后面。用 `importlib.metadata.version` 查看完整发行包版本，模块的 `__version__` 仍显示上游版本。若环境中保留了旧变量 `CT2_PROJECT_VERSION`，请取消设置或确保它与 `VERSION` 一致。

## How the version reaches the wheel

[VERSION](../VERSION) contains the numeric project version. The release tag adds a leading `v`. The build scripts above pass `<platform>.<project version>` or `sino.<project version>` to setuptools via `CT2_LOCAL_VERSION`. Run the commands above to read the source version, check a proposed tag and inspect installed package metadata. Unset `CT2_PROJECT_VERSION` if it differs from the checkout. The Hygon package keeps the vendor version `4.8.3+hygon.1.0.0` and its matching license notice. Image tags are independent of the wheel version.

The v1.0.0 tag and packages were refreshed on 2026-12-22. The [initial source snapshot](https://github.com/ifly-audio-native/CTranslate2-sino/commit/9f19c10aff3bee68eb0c72d4ede3f2d432bdffd7) remains in Git history. To check the refreshed source, clone the tag into a new directory and compare its commit to the release page. Use the current manifest when reinstalling. See the [release checklist](release-checklist.md), [changes](../CHANGELOG.md) and [build instructions](build.md).
