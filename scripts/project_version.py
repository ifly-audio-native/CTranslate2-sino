"""Read the CTranslate2-sino version shared by release builds and checks."""
import argparse
import os
from pathlib import Path
import re

VERSION_FILE = Path(__file__).resolve().parents[1] / "VERSION"


def read_version(path=VERSION_FILE):
    version = path.read_text(encoding="ascii").removesuffix("\n")
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}", version):
        raise ValueError(f"{path}: expected MAJOR.MINOR.PATCH without a v prefix")
    return version


def build_version():
    version = read_version()
    if os.environ.get("CT2_PROJECT_VERSION", version) != version:
        raise ValueError("CT2_PROJECT_VERSION must match VERSION. Unset it to use the checkout version.")
    return version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true", help="Check the legacy build environment")
    group.add_argument("--check-tag", metavar="TAG", help="Require the Git tag to match VERSION")
    args = parser.parse_args()
    try:
        version = build_version() if args.build else read_version()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.check_tag is not None and args.check_tag != f"v{version}":
        parser.error(f"Expected tag v{version}, got {args.check_tag!r}")
    print(version)


if __name__ == "__main__":
    main()
