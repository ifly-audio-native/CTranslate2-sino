# Changelog

## v1.0.0

Whisper transcription on six accelerator platforms, with a shared faster-whisper 1.2.1 frontend.

- Provide CTranslate2 4.9.3 builds for PPU, MUSA, MLU and Ascend. Include the original Hygon 4.8.3 wheel with its separate license notice.
- Reduce full garbage collection during audio decoding and optimize batched Whisper inference and timestamps on supported accelerators.
- Keep MLU decoder attention on ordinary device operators for FP16 generation calls starting with more than 64 prompts and beam size 1. Encoder fusion remains available.
- Document [attention settings](docs/flash-attention.md), [device checks](docs/testing.md), and [benchmark inputs](docs/benchmark.md).

The release tag, packages and checksums were updated on 2026-12-22.
If you used the earlier files, follow the [reinstallation instructions](docs/installation.md).

See [upstream history](CHANGELOG_UPSTREAM.md) for earlier engine releases.
