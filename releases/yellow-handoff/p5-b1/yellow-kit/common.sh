#!/bin/sh
set -eu
KIT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
CONFIG=${KIT_CONFIG:-$KIT_DIR/yellow-86.env}
test -f "$CONFIG" || { echo "KIT_CONFIG_MISSING: $CONFIG" >&2; exit 5; }
set -a
. "$CONFIG"
set +a
export KIT_DIR
export PYTHONDONTWRITEBYTECODE=1
PYTHON=${KIT_PYTHON:-}
if [ -z "$PYTHON" ]; then
    for candidate in python3.12 python3.11 python3.10 python3 python; do
        if command -v "$candidate" >/dev/null 2>&1 && "$candidate" -c 'import sys;sys.exit(sys.version_info<(3,10))' 2>/dev/null; then
            PYTHON=$(command -v "$candidate"); break
        fi
    done
fi
test -n "$PYTHON" || { echo 'PYTHON_3_10_REQUIRED: install a separate interpreter, or set KIT_PYTHON to an existing >=3.10 executable; do not modify the system Python.' >&2; exit 5; }
exec "$PYTHON" "$KIT_DIR/kit.py" "$KIT_ACTION" "$@"
