"""Normalize release notices and RECORD without changing runtime payloads."""
import argparse
import base64
import csv
import hashlib
import io
import os
from pathlib import Path
import re
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]


def normalize(source, output):
    """Publish atomically. Hygon has a separate vendor distribution procedure."""
    if "+hygon." in source.name:
        raise ValueError("Use the vendor wheel and its accompanying notice unchanged")
    frontend = source.name.startswith("faster_whisper-")
    if not frontend and not source.name.startswith("ctranslate2-"):
        raise ValueError("Unexpected distribution")
    prefix = "-".join(source.name.split("-")[:2]) + ".dist-info/"
    record = prefix + "RECORD"
    notices = {"LICENSE": (ROOT / ("faster-whisper" if frontend else "") / "LICENSE").read_bytes()}
    if frontend:
        notices["silero-vad.txt"] = (ROOT / "licenses/silero-vad.txt").read_bytes()
    else:
        notices["NOTICE"] = (ROOT / "NOTICE").read_bytes()
        notices["THIRD_PARTY_NOTICES.md"] = (ROOT / "THIRD_PARTY_NOTICES.md").read_bytes()
        for item in sorted((ROOT / "licenses").glob("*.txt")):
            if item.name != "silero-vad.txt":
                notices[item.name] = item.read_bytes()
        if "+mlu." in source.name:
            for name in ("oneDNN-LICENSE", "oneDNN-THIRD-PARTY-PROGRAMS"):
                notices[name] = (ROOT / "licenses" / name).read_bytes()

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        result = Path(tmp) / output.name
        with zipfile.ZipFile(source) as z, zipfile.ZipFile(result, "w", compression=zipfile.ZIP_DEFLATED) as out:
            names = z.namelist()
            if record not in names or len(names) != len(set(names)):
                raise ValueError("Inconsistent wheel layout")
            rows = []
            source_rows = {name: (checksum, size) for name, checksum, size in
                           csv.reader(io.StringIO(z.read(record).decode("utf-8")))}
            if set(source_rows) != set(names):
                raise ValueError("Input RECORD does not cover all files")

            def checksum(b):
                h = base64.urlsafe_b64encode(hashlib.sha256(b).digest()).decode().rstrip("=")
                return "sha256=" + h, str(len(b))

            def write(name, b, mode=0o644):
                info = zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (0o100000 | (mode & 0o777)) << 16
                out.writestr(info, b, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
                rows.append((name, *checksum(b)))

            for name in sorted(names):
                if name == record:
                    continue
                data = z.read(name)
                if source_rows[name] != checksum(data):
                    raise ValueError("Invalid input digest: " + name)
                if name == prefix + "METADATA":
                    header, sep, body = data.decode().replace("\r\n", "\n").partition("\n\n")
                    header = re.sub(r"(?m)^(Home-page|Project-URL|License-File|Author):[^\n]*\n?", "", header)
                    project = "SYSTRAN/faster-whisper" if frontend else "OpenNMT/CTranslate2"
                    author = "Guillaume Klein" if frontend else "OpenNMT"
                    header = header.rstrip() + "\nAuthor: " + author + " and the iFLYTEK Audio Project Team"
                    header += "\nProject-URL: Upstream, https://github.com/" + project
                    data = (header + (sep + body if sep else "\n")).encode()
                elif name.startswith(prefix):
                    rel = name[len(prefix):]
                    if rel.startswith("licenses/") or re.search(
                            "license|notice|third-party-programs|copying", rel, re.I):
                        key = Path(rel).name
                        if key in notices and data != notices[key]:
                            key = "original-" + key
                        if key in notices and notices[key] != data:
                            raise ValueError("Conflicting notices: " + key)
                        notices[key] = data
                        continue
                write(name, data, (z.getinfo(name).external_attr >> 16) or 0o644)
            for name, data in sorted(notices.items()):
                write(prefix + "licenses/" + name, data)
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerows(rows + [(record, "", "")])
            write(record, buf.getvalue().encode())
        os.replace(result, output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("--out", type=Path, help="Default: replace the newly built wheel")
    args = cli.parse_args()
    normalize(args.wheel, args.out or args.wheel)
