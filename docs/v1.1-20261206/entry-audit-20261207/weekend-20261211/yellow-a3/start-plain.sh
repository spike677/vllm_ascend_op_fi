#!/usr/bin/env bash
set -euo pipefail
case "${1:-}" in v4|v41) family=$1; shift ;; *) exit 2 ;; esac
[[ $# == 0 || ( $# == 1 && $1 == --print ) ]] || exit 2
exec bash "$(dirname "$0")/start-$family.sh" plain "$@"
