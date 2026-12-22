# ctranslate2-sino documentation

[简体中文](../README.md) · [English](../README_EN.md) · [User guide](guide.md) · [中文用户指南](guide_zh.md)

This repository contains the CTranslate2 backend at the root and a separately packaged [faster-whisper frontend](../faster-whisper/README.md). Both packages keep their original Python import names.

| Task | Guide |
| --- | --- |
| Download the matching pair and checksums | [v1.0.0 release](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0) |
| Prepare fixtures and inspect reports | [Testing guide](testing.md) · [Model inputs](models.md) |
| Choose a device and matching SDK | [Supported platforms](supported-platforms.md) |
| Install one backend and the shared frontend | [Installation and examples](installation.md) |
| Compile the backend or build the frontend | [Source builds](build.md) · [Dependency environments](../docker/README.md) |
| Configure and verify attention kernels | [FlashAttention 编译与使用](flash-attention.md) |
| Check offline single-device transcription | [Functional tests](../scripts/run_platform_tests.py) · [User guide](guide.md) |
| Check accuracy and batch results | [Test results](benchmark.md) · [Input hashes](input-hashes.json) |
| Reproduce the results | [Reference runner](../scripts/benchmark/README.md) · [Sample IDs](../scripts/benchmark/clean-1000.txt) |
| Understand supported configurations | [Versions and packages](release.md) |
| Contribute changes | [Contributing](../CONTRIBUTING.md) · [Changelog](../CHANGELOG.md) |

## Upstream documentation

For general engine concepts, see the [upstream CTranslate2 guide](https://opennmt.net/CTranslate2/), [engine README](../README_UPSTREAM.md) and [frontend README](../faster-whisper/README_UPSTREAM.md). Use the guides above for the six-platform setup. The upstream material below documents general engine features and examples.

To generate the Python API pages and build the Sphinx documentation, run the following from this directory with the appropriate CTranslate2 wheel already installed. Generated files under python/ and build/ stay local.

```bash
python -m pip install -r requirements.txt
python generate.py python
sphinx-build . build
```
