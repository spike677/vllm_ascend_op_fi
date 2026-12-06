jq -nr --slurpfile b "$OUT/baseline-8.json" --slurpfile f "$OUT/fault-8.json" --slurpfile r "$OUT/restored-8.json" 'def answer($x;$i): if $x.status == "NONFINITE_RESULT" then "NONFINITE_RESULT: " + (($x.error // $x.reason // "") | tostring) else ([ $x.choices[] | select(.index==$i) | (.text // .message.content) ][0] // "缺少该choice") end;
(["index","基线","故障","恢复"], ($b[0].choices | sort_by(.index) | .[] | .index as $i | [$i,answer($b[0];$i),answer($f[0];$i),answer($r[0];$i)])) | @tsv' &&
(for N in 4 8; do
  jq -eS 'if ((.choices | type) == "array" and (.choices | length) > 0) then .choices | sort_by(.index) | map({index,text:(.text // .message.content),token_ids,finish_reason}) else error("NO_VALID_CHOICES") end' "$OUT/baseline-$N.json" > "$OUT/compare-baseline-$N.json" &&
  jq -eS 'if ((.choices | type) == "array" and (.choices | length) > 0) then .choices | sort_by(.index) | map({index,text:(.text // .message.content),token_ids,finish_reason}) else error("NO_VALID_CHOICES") end' "$OUT/restored-$N.json" > "$OUT/compare-restored-$N.json" &&
  cmp "$OUT/compare-baseline-$N.json" "$OUT/compare-restored-$N.json" &&
  printf '%s token：clean 后回答和 token 记录一致\n' "$N" || exit 1
done)
