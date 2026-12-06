set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=quant.batch_scale_crowding
export OUT="$SESSION/row10-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' '0bed46e3c04663ea6d371a695cc1deee22a067ab22c523390ac55fec124af166' "$KIT/requests/$NAME-4.json" '3a70738f35251b91c949789638610d6fc536165969cb997f16b9eccf2b5d7e41' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
