#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PYTHON=${KIT_PYTHON:-}
if [ -z "$PYTHON" ]; then
  for candidate in python3.12 python3.11 python3.10 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys;sys.exit(sys.version_info<(3,10))' 2>/dev/null; then
      PYTHON=$(command -v "$candidate"); break
    fi
  done
fi
if [ -z "$PYTHON" ] || ! "$PYTHON" -c 'import sys;sys.exit(sys.version_info<(3,10))'; then
  echo 'PYTHON_3_10_REQUIRED: choose an existing >=3.10 interpreter with KIT_PYTHON; do not replace system Python.' >&2
  exit 5
fi
exec "$PYTHON" "$HERE/host_setup.py" rollback "$@"
