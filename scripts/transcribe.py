#!/usr/bin/env python3
"""Minimal Whisper transcription CLI for ctranslate2-sino.

Only depends on the installed faster_whisper package, so it works with any of the
platform backends shipped in this repository's releases.

Example:
    python scripts/transcribe.py --model models/tiny --audio jfk.flac \
        --device cuda --language en
"""

import argparse
import sys


def build_parser():
    parser = argparse.ArgumentParser(description="Transcribe an audio file with faster-whisper")
    parser.add_argument("--model", required=True, help="converted CT2 Whisper model directory")
    parser.add_argument("--audio", required=True, help="audio file to transcribe")
    parser.add_argument("--device", default="cuda", help="device, e.g. cuda, mlu, ascend (default: cuda)")
    parser.add_argument("--device-index", type=int, default=0, help="device index (default: 0)")
    parser.add_argument("--compute-type", default="float16", help="compute type (default: float16)")
    parser.add_argument("--language", default=None, help="source language, e.g. en (default: auto)")
    parser.add_argument("--beam-size", type=int, default=1, help="beam size (default: 1)")
    parser.add_argument("--flash-attention", action="store_true", help="enable FlashAttention where supported")
    parser.add_argument("--with-timestamps", action="store_true", help="print segment start/end times")
    parser.add_argument("--text-only", action="store_true", help="print only the transcript")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    from faster_whisper import WhisperModel

    model = WhisperModel(
        args.model,
        device=args.device,
        device_index=args.device_index,
        compute_type=args.compute_type,
        flash_attention=args.flash_attention,
        cpu_threads=1,
        num_workers=1,
        local_files_only=True,
    )

    segments, info = model.transcribe(
        args.audio,
        language=args.language,
        beam_size=args.beam_size,
        temperature=0.0,
        vad_filter=False,
    )

    texts = []
    for segment in segments:
        text = segment.text.strip()
        texts.append(text)
        if args.text_only:
            continue
        if args.with_timestamps:
            print(f"[{segment.start:7.2f} -> {segment.end:7.2f}] {text}")
        else:
            print(text)

    if args.text_only:
        print(" ".join(texts))

    print(
        f"# language={info.language} prob={info.language_probability:.2f} "
        f"duration={info.duration:.2f}s device={args.device} compute={args.compute_type}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
