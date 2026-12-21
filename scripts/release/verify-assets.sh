#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
exec "${PYTHON:-python3}" -I -B "$root/verify_assets.py" "$@"
