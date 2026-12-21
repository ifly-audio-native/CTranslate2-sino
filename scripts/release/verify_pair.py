#!/usr/bin/env python3
"""Check a selective v1.0.0 download before installation. Standard library only."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import re
import sys
from zipfile import BadZipFile

from verify_assets import NOTICE, WHEELS, check_wheel, require, sha

MANIFEST_SHA256 = "a8a813b38468dae52aee5a63cbc1a852689390be7b28ed2ac30dfea6880087a4"
VENDORS = {"ppu": "ppu", "musa": "musa", "mlu": "mlu", "npu": "ascend", "dcu": "hygon"}


def filenames(platform):
    vendor = VENDORS[platform]
    backend, = [n for n in WHEELS if f"+{vendor}." in n]
    frontend, = [n for n in WHEELS if n.startswith("faster_whisper-")]
    return [backend, frontend] + ([NOTICE] if platform == "dcu" else [])


def verify_pair(folder, platform):
    manifest = folder / "SHA256SUMS"
    require(manifest.is_file() and not manifest.is_symlink(), "Missing or linked SHA256SUMS")
    require(sha(manifest) == MANIFEST_SHA256, "Expected v1.0.0 SHA256SUMS")
    sums = {}
    for line in manifest.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        require(re.fullmatch("[0-9a-f]{64}", digest) and name not in sums, "Bad manifest")
        sums[name] = digest
    for name in filenames(platform):
        path = folder / name
        require(path.is_file() and not path.is_symlink(), f"Missing or linked file: {name}")
        require(sha(path) == sums[name], f"Checksum mismatch: {name}")
        if name in WHEELS:
            check_wheel(path)
        else:
            print("OK", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=VENDORS)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--names", action="store_true",
                        help="Write just the verified backend and frontend names to stdout")
    args = parser.parse_args()
    try:
        if args.names:
            with redirect_stdout(sys.stderr):
                verify_pair(args.folder, args.platform)
            print(*filenames(args.platform)[:2], sep="\n")
        else:
            verify_pair(args.folder, args.platform)
    except (OSError, ValueError, KeyError, IndexError, BadZipFile) as error:
        sys.exit(f"FAILED: {error}")


if __name__ == "__main__":
    main()
