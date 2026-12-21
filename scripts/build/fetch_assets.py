#!/usr/bin/env python3
"""Fetch pinned test fixtures or verify an offline copy. Requires Python 3.10+."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
from tempfile import NamedTemporaryFile
from urllib.error import URLError
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = Path(__file__).with_name("assets.json")
JFK = "faster-whisper/tests/data/jfk.flac"
PREFIXES = {
    "native": "tests/data/",
    "frontend": "faster-whisper/tests/data/",
    "vad": "faster-whisper/faster_whisper/assets/",
}
GROUPS = ("jfk", *PREFIXES, "all")


def select(entries, group):
    seen = set()
    for row in entries:
        name = row["file"]
        path = PurePosixPath(name)
        if (path.is_absolute() or ".." in path.parts or name != path.as_posix()
                or "\\" in name or ":" in name or name in seen):
            raise ValueError(f"Invalid or duplicate asset path: {name}")
        seen.add(name)
        kind = next((k for k, prefix in PREFIXES.items() if name.startswith(prefix)), None)
        if not kind or not re.fullmatch(r"[a-f0-9]{64}", row["sha256"]):
            raise ValueError(f"Unknown asset or invalid digest: {name}")
        project = "OpenNMT/CTranslate2" if kind == "native" else "SYSTRAN/faster-whisper"
        remote = name.removeprefix("faster-whisper/")
        expected = rf"https://raw\.githubusercontent\.com/{project}/[a-f0-9]{{40}}/{re.escape(remote)}"
        if not re.fullmatch(expected, row["url"]):
            raise ValueError(f"Expected a commit-pinned upstream URL for {name}")
        if group in ("all", kind) or (group == "jfk" and name == JFK):
            yield row


def check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch for {path.name}")


def restore(row, root, offline=False):
    root = root.resolve()
    dest = root / row["file"]
    if dest.is_symlink() or not dest.resolve().is_relative_to(root):
        raise ValueError(f"Unsafe destination: {row['file']}")
    if dest.exists() or offline:
        check(dest, row["sha256"])
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=dest.parent, delete=False) as temporary:
        tmp = Path(temporary.name)
    try:
        with urlopen(row["url"], timeout=90) as source, tmp.open("wb") as out:
            shutil.copyfileobj(source, out, 1024 * 1024)
        check(tmp, row["sha256"])
        # The DCU container reads the pinned, public JFK recording as a different UID.
        # Never modify permissions on files already supplied by the user.
        if row["file"] == JFK and os.name == "posix":
            tmp.chmod(0o644)
        # Atomically publish a checked file without replacing a concurrent writer.
        try:
            os.link(tmp, dest)
        except FileExistsError:
            check(dest, row["sha256"])
    finally:
        tmp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, default="jfk")
    parser.add_argument("--root", type=Path, default=ROOT, help="Root for the manifest paths")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List paths and SHA256 without network access")
    mode.add_argument("--check", action="store_true", help="Verify local files only")
    args = parser.parse_args(argv)
    entries = json.loads(MANIFEST.read_text(encoding="utf-8"))
    selected = list(select(entries, args.group))
    if not selected:
        raise ValueError(f"No fixtures in group {args.group}")
    for row in selected:
        if args.list:
            print(row["sha256"], row["file"], sep="  ")
        else:
            restore(row, args.root, args.check)
            print("OK", row["file"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, URLError) as exc:
        sys.exit(f"Fixture check failed: {exc}")
