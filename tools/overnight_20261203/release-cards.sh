#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec /root/miniconda3/bin/python -S "$HERE/release_cards.py"
