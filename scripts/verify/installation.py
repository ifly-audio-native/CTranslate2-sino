"""Check an installed release pair on a single accelerator."""
import argparse
import importlib.metadata as md
from pathlib import Path
import re
import sys

import ctranslate2 as ct
import faster_whisper as fw
from faster_whisper import WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_version import read_version
from wheel_versions import backend_version

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("platform", choices=["ppu", "musa", "mlu", "npu", "dcu"])
parser.add_argument("model")
parser.add_argument("audio")
parser.add_argument("--jfk", action="store_true", help="Compare the 22 reference words in the JFK fixture")
parser.add_argument("--flash-attention", action="store_true", help="Request FA for PPU or MUSA")
args = parser.parse_args()
if args.flash_attention and args.platform not in ("ppu", "musa"):
    parser.error("Use the platform flags in docs/flash-attention.md for MLU and NPU. DCU has no FA.")
upstream = "4.8.3" if args.platform == "dcu" else "4.9.3"
vendor = {"dcu": "hygon", "npu": "ascend"}.get(args.platform, args.platform)
ct_dist = md.version("ctranslate2")
fw_dist = md.version("faster-whisper")
if ct.__version__ != upstream or fw.__version__ != "1.2.1":
    sys.exit("Unexpected module versions")
project = read_version()
if ct_dist != backend_version(vendor, project) or fw_dist != f"1.2.1+sino.{project}":
    sys.exit(f"Unexpected distribution versions: {ct_dist} / {fw_dist}")
device = {"mlu": "mlu", "npu": "ascend"}.get(args.platform, "cuda")
if device == "cuda":
    count = ct.get_cuda_device_count()
elif device == "mlu":
    count = ct.get_mlu_device_count()
else:
    count = ct.get_device_count(device)
if count != 1:
    sys.exit(f"Expected one visible {device} device, got {count}")
model = WhisperModel(
    args.model, device=device, device_index=0, compute_type="float16",
    flash_attention=args.flash_attention, cpu_threads=1, num_workers=1,
    local_files_only=True,
)
segments, info = model.transcribe(
    args.audio, language="en", temperature=0.0, beam_size=1 if args.platform == "ppu" else 5,
    best_of=1, vad_filter=False, condition_on_previous_text=False,
)
text = " ".join(s.text.strip() for s in segments)
lib = Path(ct.__file__).resolve().parent / "libctranslate2.so.4"
if (model.model.device != device or model.model.compute_type != "float16"
        or not text.strip() or str(lib) not in Path("/proc/self/maps").read_text()):
    sys.exit("Check device, precision, library path and transcript")
print(str(lib), model.model.device, model.model.compute_type, info.duration, ct_dist, fw_dist)
print(text)
if args.jfk:
    expected = ("AND SO MY FELLOW AMERICANS ASK NOT WHAT YOUR COUNTRY CAN DO FOR YOU "
                "ASK WHAT YOU CAN DO FOR YOUR COUNTRY").split()
    if re.findall("[A-Z0-9]+", text.upper()) != expected:
        sys.exit("JFK transcript differs from the reference")
    print("JFK PASS 22/22 words")
