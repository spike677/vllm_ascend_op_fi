set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=rope.position_clip
export OUT="$SESSION/row6-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' 'cfffd8a15777421ea20a6e94074516f96e46b59d284800a52f6324d6fa831f73' "$KIT/requests/$NAME-4.json" 'cc19b21ae2eba4c338568bdd3462b792f72c874f1a8af73f1f1aacf9d2a7e89e' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
