#!/usr/bin/env python3
"""Run offline, single-device Whisper function checks on the selected CT2 build."""
import argparse
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import re
import sys

from project_version import read_version
from wheel_versions import backend_version

PROJECT_VERSION = read_version()
DEVICES = {"ppu": "cuda", "musa": "cuda", "mlu": "mlu", "npu": "ascend",
           "dcu": "cuda", "nvidia": "cuda"}
MODELS = ("tiny", "tiny.en", "base.en", "small", "small.en",
          "distil-large-v3.5-ct2", "large-v3")
JFK_SHA256 = "63a4b1e4c1dc655ac70961ffbf518acd249df237e5a0152faae9a4a836949715"
JFK_WORDS = ("AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU "
             "ASK WHAT YOU CAN DO FOR YOUR COUNTRY").split()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def environment(platform):
    import ctranslate2 as ct
    import faster_whisper as fw

    device = DEVICES[platform]
    backend = "4.8.3" if platform == "dcu" else "4.9.3"
    vendor = {"npu": "ascend", "dcu": "hygon"}.get(platform, platform)
    ct_dist = metadata.version("ctranslate2")
    fw_dist = metadata.version("faster-whisper")
    frontend = f"1.2.1+sino.{PROJECT_VERSION}"
    require(ct.__version__ == backend and fw.__version__ == "1.2.1",
            "Check the backend and frontend module versions")
    if platform == "nvidia":
        require(ct_dist == backend and fw_dist in ("1.2.1", frontend),
                "NVIDIA uses the source-built CUDA backend")
    else:
        require(ct_dist == backend_version(vendor, PROJECT_VERSION) and fw_dist == frontend,
                f"Install the selected v{PROJECT_VERSION} backend and shared frontend together")
        native = Path(ct.__file__).resolve().with_name("libctranslate2.so.4")
        mappings = Path("/proc/self/maps").read_text()
        require(str(native) in mappings, "Expected the installed wheel's native library")
    if device == "cuda":
        count = ct.get_cuda_device_count()
    elif device == "mlu":
        count = ct.get_mlu_device_count()
    else:
        count = ct.get_device_count(device)
    require(count == 1, f"Expose one {device} device, found {count}")
    return dict(platform=platform, device=device, visible_devices=count, backend=ct_dist,
                frontend=fw_dist, python=sys.version.split()[0])


def transcribe(name, directory, audio, device):
    from faster_whisper import WhisperModel

    model = WhisperModel(str(directory), device=device, device_index=0,
                         compute_type="float16", flash_attention=False, cpu_threads=1,
                         num_workers=1, local_files_only=True)
    require((model.model.device, model.model.compute_type) == (device, "float16"),
            f"{name}: unexpected backend or compute type")
    segments, info = model.transcribe(str(audio), language="en", task="transcribe",
                                      temperature=0.0, beam_size=1, best_of=1,
                                      condition_on_previous_text=False, vad_filter=False,
                                      word_timestamps=False, without_timestamps=False)
    rows = list(segments)
    text = " ".join(s.text.strip() for s in rows).strip()
    require(text and info.language == "en", f"{name}: expected English transcription")
    require(all(math.isfinite(s.start) and math.isfinite(s.end) and
                0 <= s.start <= s.end <= info.duration + 0.02 for s in rows),
            f"{name}: invalid segment boundaries")
    result = dict(model=name, device=model.model.device, compute_type=model.model.compute_type,
                  nonempty=True, timestamps=True, segments=len(rows))
    if name == "tiny":
        require(re.findall("[A-Z0-9]+", text.upper()) == JFK_WORDS, "JFK text mismatch")
        result["reference_match"] = True
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--platform", choices=DEVICES, required=True)
    cli.add_argument("--suite", choices=("env", "smoke", "integration"), default="env")
    cli.add_argument("--models", type=Path, help="Directory of converted Whisper models")
    cli.add_argument("--audio", type=Path, help="Pinned JFK FLAC recording")
    cli.add_argument("--output", type=Path, help="New JSON file for the local report")
    args = cli.parse_args()
    if args.suite != "env" and (not args.models or not args.audio):
        cli.error("smoke and integration require --models and --audio")
    if args.output and args.output.exists():
        cli.error("Use a new output filename")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["CT2_ASCEND_FUSED_ATTENTION"] = "off"
    for key in list(os.environ):
        if key.startswith("CT2_MLU_COMPARE_CNNL_"):
            os.environ.pop(key)
    if args.platform == "dcu":
        os.environ["CT2_CUDA_ALLOW_FP16"] = "1"
    report = dict(suite=args.suite, models=[], status="FAIL")
    try:
        report["environment"] = environment(args.platform)
        if args.suite != "env":
            require(hashlib.sha256(args.audio.read_bytes()).hexdigest() == JFK_SHA256,
                    "Use the JFK fixture specified in scripts/build/assets.json")
            models = MODELS if args.suite == "integration" else ("tiny",)
            for name in models:
                directory = args.models / name
                for file in ("model.bin", "tokenizer.json"):
                    require((directory / file).is_file(), f"{name}: missing {file}")
                row = transcribe(name, directory, args.audio, DEVICES[args.platform])
                report["models"].append(row)
                print(name, "PASS", flush=True)
        report["status"] = "PASS"
    except Exception as exc:
        report["error"] = str(exc)
    data = json.dumps(report, ensure_ascii=False)
    print("CT2_RESULT", data)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8") as stream:
            stream.write(data + "\n")
    return int(report["status"] != "PASS")


if __name__ == "__main__":
    sys.exit(main())
