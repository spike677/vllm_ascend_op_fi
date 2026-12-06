dcat "clean $NAME" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/restored-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/restored-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/restored-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/restored-8.json" > /dev/null &&
jq '{status:(.status // "OK"), error:.error, reason:.reason, choices:((.choices // []) | sort_by(.index) | map({index,text:(.text // .message.content),finish_reason}))}' "$OUT/restored-8.json"
