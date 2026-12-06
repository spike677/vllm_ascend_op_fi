curl -fsS --max-time 30 -H 'Content-Type: application/json' --data-binary '{}' "$URL/reset_encoder_cache" > "$OUT/fault-4-cache.json" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/chat/completions" > "$OUT/fault-4.json" &&
jq -e '(.status == "NONFINITE_RESULT") or ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/fault-4.json" > /dev/null &&
curl -fsS --max-time 30 -H 'Content-Type: application/json' --data-binary '{}' "$URL/reset_encoder_cache" > "$OUT/fault-8-cache.json" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/chat/completions" > "$OUT/fault-8.json" &&
jq -e '(.status == "NONFINITE_RESULT") or ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/fault-8.json" > /dev/null &&
jq '{status:(.status // "OK"), error:.error, reason:.reason, choices:((.choices // []) | sort_by(.index) | map({index,text:(.text // .message.content),finish_reason}))}' "$OUT/fault-8.json" &&
dcat "query $NAME"
