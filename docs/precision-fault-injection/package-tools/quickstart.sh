#!/usr/bin/env bash
set -euo pipefail
: "${USAGE_DIR:?请设置使用包解压目录的绝对路径}"
: "${SERVICE_PORT:?请设置管理员提供的服务端口}"
export SERVICE_URL="http://127.0.0.1:$SERVICE_PORT"
export DCAT_B3_URL="$SERVICE_URL"
EXAMPLE_REQUESTS="$USAGE_DIR/examples"
NAME=weight.requant_bias
OUT="$PWD/demo-weight-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$OUT"
trap 'printf "操作中止，原件保留在 %s；若已注入，请按文档检查并 clean，不要重跑整个脚本。\n" "$OUT" >&2' ERR
for tool in dcat curl jq python; do command -v "$tool" >/dev/null; done
curl -fsS --max-time 30 "$SERVICE_URL/b3/readiness"
curl -fsS --max-time 30 -H 'Content-Type: application/json' \
  "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit-before.json"
python "$USAGE_DIR/scripts/check_audit.py" "$OUT/audit-before.json"
dcat "list fault"
dcat "show $NAME"
infer_stage() {
  local stage="$1" k
  for k in 4 8; do
    curl -fsS --max-time 300 -H 'Content-Type: application/json' \
      "$SERVICE_URL/v1/completions" \
      --data-binary @"$EXAMPLE_REQUESTS/requests/$NAME-$k.json" \
      -o "$OUT/$stage-$k.json" -w 'HTTP=%{http_code}\n'
    jq -e '.choices | type == "array" and length > 0' "$OUT/$stage-$k.json" >/dev/null
    jq '{status,reason,choices:[.choices[] | {index,text,finish_reason}]}' "$OUT/$stage-$k.json"
  done
}
infer_stage baseline
dcat "inject $NAME"
infer_stage fault
dcat "query $NAME"
dcat "clean $NAME"
infer_stage restored
python "$USAGE_DIR/scripts/compare_restored.py" "$OUT"
curl -fsS --max-time 30 -H 'Content-Type: application/json' \
  "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit.json"
python "$USAGE_DIR/scripts/check_audit.py" "$OUT/audit.json"
printf '操作完成，原件目录：%s\n' "$OUT"
