#!/usr/bin/env python3
"""Check model files against the platform-specific benchmark fingerprints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_platform_tests import MODELS


def verify(folder, expected, models):
    failures = []
    for model in models:
        files = {key: value for key, value in expected.items() if key.startswith(model + "/")}
        if not {model + "/model.bin", model + "/tokenizer.json"} <= files.keys():
            raise ValueError(f"Incomplete manifest for {model}")
        for key, expected_digest in sorted(files.items()):
            path = folder / key
            if not path.is_file():
                failures.append("MISSING " + key)
                continue
            h = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            if h.hexdigest() != expected_digest:
                failures.append("DIFFERENT " + key)
            else:
                print("OK", key)
    return failures


def main():
    inputs = json.loads((ROOT / "docs/input-hashes.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=sorted(inputs), help="Reference set to compare against")
    parser.add_argument("folder", type=Path, help="Parent of the converted model directories")
    parser.add_argument("--model", choices=MODELS, action="append", help="Repeat to select a subset")
    args = parser.parse_args()
    errors = verify(args.folder, inputs[args.platform], args.model or MODELS)
    if errors:
        sys.exit("\n".join(errors))


if __name__ == "__main__":
    main()
