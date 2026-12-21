#!/usr/bin/env python3
"""Validate one or more CT2 functional reports, including recorded failures."""
import argparse
import json
from pathlib import Path
import sys

from jsonschema import Draft202012Validator

SCHEMA = Path(__file__).resolve().parents[2] / "docs/testing/summary.schema.json"


def validator():
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    check = validator()
    invalid = False
    for path in args.files:
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            error = next(check.iter_errors(report), None)
            if error:
                raise ValueError(f"{error.json_path}: {error.message}")
            print(f"{path.name}: valid {report['suite']} report, status {report['status']}")
        except (OSError, ValueError) as exc:
            print(f"{path.name}: {exc}", file=sys.stderr)
            invalid = True
    return int(invalid)


if __name__ == "__main__":
    sys.exit(main())
