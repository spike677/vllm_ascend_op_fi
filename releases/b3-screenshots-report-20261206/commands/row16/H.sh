set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=vision.compute_precision
export OUT="$SESSION/row16-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' 'd888b571bcbab0690b61425de274bbfba27da7e4f1efae2d354f45359ca87ff9' "$KIT/requests/$NAME-4.json" '7ef0bf1f1d9bac0e2f5f4dc2ab67fa48d8790eef7667d524b612a580e6409f02' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -fsS --max-time 30 -H 'Content-Type: application/json' --data-binary '{}' "$URL/reset_encoder_cache" > "$OUT/baseline-4-cache.json" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/chat/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -fsS --max-time 30 -H 'Content-Type: application/json' --data-binary '{}' "$URL/reset_encoder_cache" > "$OUT/baseline-8-cache.json" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/chat/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
