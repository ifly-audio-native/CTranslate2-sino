# Changelog

## v1.0.0

Whisper transcription on six accelerator platforms.

- Integrates four CTranslate2 4.9.3 accelerator builds (PPU, MUSA, MLU, Ascend) and the
  separate Hygon CTranslate2 4.8.3 wheel with a single faster-whisper 1.2.1 frontend.
- Supports tiled FP16 Dense operations on MLU in the `mlu.1.0.0` build.
- Packages the shared `sino.1.0.0` frontend with the same Python runtime files and VAD asset as
  the platform builds.
- Documents [benchmarks](docs/benchmark.md), [attention settings](docs/flash-attention.md)
  and [supported platforms](docs/supported-platforms.md).
- Provides issue and pull request templates, a security policy,
  a release checklist and an asset verification workflow.

See [upstream history](CHANGELOG_UPSTREAM.md) for earlier engine releases.
