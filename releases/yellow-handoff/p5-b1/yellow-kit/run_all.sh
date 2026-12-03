#!/bin/sh
set -eu
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
optional=0
tp4=0
dry=
for arg in "$@"; do
    case "$arg" in
        --with-optional) optional=1 ;;
        --tp4) tp4=1 ;;
        --dry-run) dry=--dry-run ;;
        *) echo "Unknown option: $arg" >&2; exit 2 ;;
    esac
done
for n in 0 1 2 3 4 5 6 7; do sh "$HERE/run_T$n.sh" ${dry:+$dry}; done
if [ "$optional" -eq 1 ]; then
    sh "$HERE/run_T8.sh" ${dry:+$dry}
    sh "$HERE/run_T9.sh" ${dry:+$dry}
fi
if [ "$tp4" -eq 1 ]; then sh "$HERE/run_T10.sh" ${dry:+$dry}; fi
