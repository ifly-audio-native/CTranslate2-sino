"""Offline release verification. Python 3.10+, standard library only."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path, PurePosixPath
import re
import sys
from zipfile import ZipFile, BadZipFile

# The offline verifier also runs with python -I, which omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from project_version import read_version
from wheel_versions import HYGON_VERSION, backend_version

PROJECT_VERSION = read_version()
NOTICE = f"ctranslate2-{HYGON_VERSION}-LICENSE-NOTICE.md"
DOCUMENTS = {"INSTALL.md", "FLASH_ATTENTION.md", "benchmark.md",
             "RELEASE_NOTES.md", "THIRD_PARTY_NOTICES.md"}
WHEELS = {
    f"ctranslate2-{backend_version(vendor, PROJECT_VERSION)}-cp310-cp310-linux_{arch}.whl"
    for vendor, arch in [
        ("ppu", "x86_64"), ("musa", "x86_64"), ("mlu", "x86_64"),
        ("ascend", "aarch64"), ("hygon", "x86_64"),
    ]
} | {f"faster_whisper-1.2.1+sino.{PROJECT_VERSION}-py3-none-any.whl"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_wheel(path):
    name, version, py, abi, platform = path.stem.split("-")
    info = f"{name}-{version}.dist-info/"
    lic = info + "licenses/"
    with ZipFile(path) as z:
        names = set(z.namelist())
        require(len(names) == len(z.infolist()), "Duplicate archive entry")
        require(all(n and not n.startswith("/") and "\\" not in n and ":" not in n
                    and ".." not in PurePosixPath(n).parts for n in names), "Bad wheel path")
        require({n for n in names if n.endswith(".dist-info/METADATA")} == {info + "METADATA"},
                "Unexpected dist-info")
        meta = z.read(info + "METADATA")
        fields = BytesParser().parsebytes(meta)
        require(fields["Name"] == name.replace("_", "-") and fields["Version"] == version,
                "Distribution name or version mismatch")
        require(not re.search(rb"<(?:ORG|REPO)>", meta), "Unresolved project URL")
        wheel = BytesParser().parsebytes(z.read(info + "WHEEL"))
        require("Build" not in wheel and wheel.get_all("Tag") == [f"{py}-{abi}-{platform}"],
                "Unexpected build or compatibility tag")
        record = info + "RECORD"
        rows = list(csv.reader(io.StringIO(z.read(record).decode("utf-8"))))
        require(len(rows) == len(names) and {r[0] for r in rows} == names, "RECORD coverage")
        for member, digest, size in rows:
            if member == record:
                require(not digest and not size, "RECORD self reference")
                continue
            h = hashlib.sha256()
            with z.open(member) as fp:
                for chunk in iter(lambda: fp.read(1024 * 1024), b""):
                    h.update(chunk)
            actual = base64.urlsafe_b64encode(h.digest()).decode().rstrip("=")
            require(digest == "sha256=" + actual and size == str(z.getinfo(member).file_size),
                    "Invalid RECORD row for " + member)
        if name == "faster_whisper":
            require(b"SYSTRAN" in z.read(lic + "LICENSE"), "Missing frontend attribution")
            require(b"Silero" in z.read(lic + "silero-vad.txt"), "Missing VAD attribution")
            asset = z.read("faster_whisper/assets/silero_vad_v6.onnx")
            require(hashlib.sha256(asset).hexdigest() ==
                    "914fd98ac0a73d69ba1e70c9b1d66acb740eff90500dfde08b89a961b168a6a9",
                    "Unexpected VAD asset")
        else:
            require("ctranslate2/libctranslate2.so.4" in names and
                    any(n.startswith("ctranslate2/_ext.") and n.endswith(".so") for n in names),
                    "Missing native files")
            if "+hygon." in version:
                require(z.read("ctranslate2/LICENSE.openblas").strip(), "Missing OpenBLAS notice")
            else:
                require(all(x in z.read(lic + "LICENSE") for x in (b"SYSTRAN", b"OpenNMT")),
                        "Missing CT2 attribution")
                for item in ("NOTICE", "THIRD_PARTY_NOTICES.md", "ct2.txt", "cpu_features.txt",
                             "spdlog.txt"):
                    require(z.read(lic + item).strip(), "Missing notice " + item)
                if "+mlu." in version:
                    for item in ("oneDNN-LICENSE", "oneDNN-THIRD-PARTY-PROGRAMS"):
                        require(z.read(lic + item).strip(), "Missing notice " + item)
    print("OK", path.name, len(rows), "entries")


def verify(folder, expected=None, wheels_only=False):
    manifest = folder / "SHA256SUMS"
    require(not manifest.is_symlink(), "Unexpected manifest link")
    if expected:
        require(sha(manifest) == expected.lower(), "Manifest differs from approved hash")
    data = manifest.read_bytes()
    require(b"\r" not in data and data.endswith(b"\n"), "SHA256SUMS must use LF")
    entries = {}
    for line in data.decode("ascii").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_+.-]+)", line)
        require(match is not None, "Bad manifest entry")
        digest, name = match.groups()
        require(name not in entries, "Duplicate manifest entry")
        entries[name] = digest
    required = WHEELS | {NOTICE} | (set() if wheels_only else DOCUMENTS)
    require(set(entries) == required, "Manifest mismatch " + str(sorted(set(entries) ^ required)))
    actual = {x.name for x in folder.iterdir()}
    if wheels_only:
        actual -= {"repack-map.csv", "fix-map.csv"}
    require(actual == required | {"SHA256SUMS"}, "Missing or extra release files")
    for name, digest in entries.items():
        p = folder / name
        require(not p.is_symlink() and p.is_file() and p.stat().st_size and sha(p) == digest,
                "Invalid asset " + name)
    notice = (folder / NOTICE).read_text(encoding="utf-8")
    require(all(s in notice for s in (next(x for x in WHEELS if "+hygon." in x),
                                      "SYSTRAN", "OpenNMT", "Permission is hereby granted",
                                      "THE SOFTWARE IS PROVIDED")), "Incomplete vendor notice")
    if not wheels_only:
        notes = (folder / "RELEASE_NOTES.md").read_text(encoding="utf-8")
        for name in WHEELS:
            require(any(name in line and entries[name][:16] in line for line in notes.splitlines()),
                    "Release notes mismatch " + name)
        for name in DOCUMENTS | {NOTICE}:
            doc = (folder / name).read_text(encoding="utf-8")
            require(not re.search(r"<(?:ORG|REPO)>|known-issues[.]md", doc),
                    "Stale reference in " + name)
    for name in sorted(WHEELS):
        check_wheel(folder / name)
    print("OK: 6 package(s) verified,", len(entries), "checksums, Hygon notice included")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--manifest-sha256", help="Independently approved SHA256SUMS digest")
    cli.add_argument("--wheels-only", action="store_true", help="Internal staging directory only")
    args = cli.parse_args()
    try:
        verify(args.folder, args.manifest_sha256, args.wheels_only)
    except (OSError, KeyError, ValueError, BadZipFile, IndexError) as e:
        sys.exit(f"FAILED: {e}")
