#!/usr/bin/env bash
# Wrapper around the MUSA compiler used by cmake/musa.cmake.
#
# It keeps the original MUSA include paths and additionally injects
# -ffile-prefix-map / -fmacro-prefix-map so that assert messages and __FILE__
# strings do not embed absolute build paths or internal dependency prefixes.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

PREFIX_MAP=(-ffile-prefix-map="$REPO"=. -fmacro-prefix-map="$REPO"=.)
for dep in /opt/ct2-deps /opt/ct2-mate; do
  if [ -d "$dep" ]; then
    PREFIX_MAP+=(-ffile-prefix-map="$dep=/$(basename "$dep")")
  fi
done

exec "$MUSA_HOME/bin/mcc" "--musa-path=$MUSA_HOME" \
  "-I$CT2_NATIVE_ROOT/muthrust" "-I$CT2_NATIVE_ROOT/mualg" \
  "${PREFIX_MAP[@]}" "$@"
