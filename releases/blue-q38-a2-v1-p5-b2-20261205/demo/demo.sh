#!/bin/sh
set -eu
[ "$#" -eq 1 ] || { echo 'usage: demo.sh <library-row>' >&2; exit 2; }
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
case "$1" in 6|10|38) SCRIPT=special_demo.py;; *) SCRIPT=demo.py;; esac
exec /opt/dcatpfi-b2/venv/bin/python "$HERE/$SCRIPT" "$1"   --entry /opt/tool_0113_b2/dcat/dcat --python /opt/dcatpfi-b2/venv/bin/python   --ready /opt/dcatpfi-b2/service/ready.json --output "/opt/dcatpfi-b2/evidence/demo-row$1-$(date +%s)"
