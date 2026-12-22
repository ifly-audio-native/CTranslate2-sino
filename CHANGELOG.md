# Changelog

## v1.0.1

- Reduce Python garbage collection during audio decoding in the shared faster-whisper frontend.
- Optimize batched Whisper decoding and timestamp handling on Ascend, MLU, MUSA and PPU.
- Use ordinary MLU attention for both decoder paths when FP16 Whisper generation
  starts with more than 64 prompts and `beam_size=1`. Encoder fusion stays available.
- Keep the Hygon backend and license notice at the original vendor revision.
- Document [batch controls](docs/testing.md) and [attention settings](docs/flash-attention.md).
  The published full-split [WER tables](docs/benchmark.md) remain the v1.0.0 measurements.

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
