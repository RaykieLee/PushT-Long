#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
export PYTHONUTF8=1
for p in python3.12 python3.11 python3; do
  if command -v "$p" >/dev/null 2>&1; then
    exec "$p" setup_demo.py "$@"
  fi
done
echo 'Install Python 3.11 or 3.12 and run this script again.' >&2
exit 1
