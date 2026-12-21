# Versions and packages

The project version identifies the combined source tree. CTranslate2 and faster-whisper retain separate upstream package versions. The current release is [v1.0.0](https://github.com/ifly-audio-native/CTranslate2-sino/releases/tag/v1.0.0).

| Component | Version | How to select it |
| --- | --- | --- |
| CTranslate2 | 4.9.3 | Choose exactly one matching build for PPU, MUSA, MLU or Ascend |
| Hygon CTranslate2 | 4.8.3 | Vendor HIP backend for BW1000 |
| faster-whisper | 1.2.1 | Use the shared sino.1.0.0 frontend with one backend |

The wheel version carries the platform and the project version as a local version label, for example `4.9.3+ppu.1.0.0`. The local version distinguishes accelerators that share a Python ABI and machine architecture. The `linux_*` platform tag means the wheel is built for one device stack and installed from an explicit filename, not resolved from an index. Select by the [platform table](installation.md) and verify the exact filenames against the accompanying SHA256SUMS before installing.

A source checkout contains the engine, Python bindings, frontend and validation scripts. The backend wheels include the native CT2 library. Install the vendor runtime and drivers separately and supply converted model files. The DCU backend is provided by the vendor as a 4.8.3 binary.

See [changes](../CHANGELOG.md) and [build instructions](build.md).
