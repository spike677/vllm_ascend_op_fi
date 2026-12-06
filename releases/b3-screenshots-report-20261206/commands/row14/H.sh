set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=kv.key_quant.fp8_coarse.head_post
export OUT="$SESSION/row14-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' '702b2ba6d3d96f89a3134c1ea9ed71c2f699a8fdc8f061c021aac0d151db72f7' "$KIT/requests/$NAME-4.json" 'a4e25c01dffb1465e3a9186dd8d189d5caf5ad37c64e41d7a85d1369f5ccb259' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
