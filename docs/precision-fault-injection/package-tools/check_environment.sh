#!/usr/bin/env bash
# Read-only metadata check. Does not import accelerator modules or load libraries.
set -euo pipefail
SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec "${PYTHON:-python3}" -B "$SCRIPT_DIR/check_environment.py" "$@"
