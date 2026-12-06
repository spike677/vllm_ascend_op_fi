set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=lm_head.vocabulary_collapse
export OUT="$SESSION/row12-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' 'e04f164159f88af944baf2ae6fdb555ac3e1ddbc3c56cd5be42c118d4df4b265' "$KIT/requests/$NAME-4.json" '2628da925abb79f7a8278f22387971548b2eff58aa9d2b4b246aee9dee92f0ce' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
