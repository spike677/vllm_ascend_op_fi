#!/bin/sh
# Run on the host. Product control belongs to dcat, measurement never controls it.
set -eu
DCAT=/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat
BIN=${DCATPFI_VENV:-/opt/dcatpfi/venv312}/bin
: "${DCAT_EFFECT_SOCKET:?trusted measurement socket required}"
: "${DCAT_DEMO_HTTP_SOCKET:?trusted HTTP Unix socket required}"
: "${DCAT_DEMO_OUTPUT:?new output directory required}"
[ "$#" -eq 1 ] || { echo 'usage: demo.sh <row>'; exit 2; }
case "$1" in
  18) NAME=18.variance_under4 ;;
  14) NAME=external.row14_int8_token_post ;;
  7) NAME=external.module_input_gain ;;
  *) echo 'This staged demonstration contains rows 18, 14, 7; see per-row plan for other profiles.'; exit 4 ;;
esac
mkdir "$DCAT_DEMO_OUTPUT"
OUT=$DCAT_DEMO_OUTPUT
active=0
cleanup() {
  code=$?
  trap - EXIT HUP INT TERM
  if [ "$active" -eq 1 ]; then
    if ! "$DCAT" "clean $NAME" > "$OUT/failure-clean.txt" 2>&1; then
      echo 'Fault cleanup failed: retain service isolation and inspect recovery_required.' >&2
      code=5
    fi
  fi
  exit "$code"
}
trap cleanup EXIT
trap 'exit 130' HUP INT TERM
http_request() {
  destination=$1
  shift
  # Older deployment curl has no --fail-with-body. Preserve the response body
  # while independently rejecting HTTP errors and transport failures.
  http_code=$(curl --silent --show-error --unix-socket "$DCAT_DEMO_HTTP_SOCKET" --output "$destination" --write-out '%{http_code}' "$@") || return $?
  case "$http_code" in
    2??) return 0 ;;
    *) echo "HTTP request failed: $http_code (body: $destination)" >&2; return 22 ;;
  esac
}
request() {
  http_request "$OUT/$1.json" -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","temperature":0,"seed":42,"max_tokens":32,"logprobs":5}' http://localhost/v1/completions
  cat "$OUT/$1.json"
}
"$DCAT" "list fault"
"$DCAT" "show $NAME"
request baseline
"$BIN/dcatpfi-effect" baseline "$NAME" --output "$OUT/measurement-baseline.json"
"$DCAT" "inject $NAME"
active=1
request fault
"$BIN/dcatpfi-effect" measure "$NAME" --output "$OUT/measurement-fault.json"
"$DCAT" "query $NAME"
"$DCAT" "clean $NAME"
active=0
request health
"$BIN/dcatpfi-effect" report "$NAME" --output "$OUT/measurement-report.json"
http_request "$OUT/audit.json" http://localhost/audit
cat "$OUT/audit.json"
"$BIN/python" - "$OUT/audit.json" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))['ranks']
assert sorted(r['rank'] for r in rows)==[0,1]
assert all(r[k]==0 for r in rows for k in ('leases','owners','bindings','wrappers'))
print('audit=0 on ranks 0,1')
PY
