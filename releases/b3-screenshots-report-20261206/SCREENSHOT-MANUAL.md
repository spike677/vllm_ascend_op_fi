# B.3 rc1 手工截图操作手册（本轮实际方式）

本手册随报告修订，产品仍为rc1。本次仅整理文档，服务保持停止；要重做时由负责人另行启动服务并提供容器名与URL。旧补充包 SCREENSHOT-MANUAL.md 的 infer_sequence.py 流程不再用于本轮截图。

## 取件

[产品ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/54c8512545b602322204b4bf88ada03124653781/releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip)，SHA256 `a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a`。
[补充ZIP / KIT](https://github.com/spike677/vllm_ascend_op_fi/raw/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip)，SHA256 `56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85`。

## 初始化与执行顺序

commands/first-step-ready-list.sh 和 combined-first-step-ready-list.sh 是本次已执行的初始化原文，包含当次容器和URL，不会启动服务。新窗口需替换为实际值，不能照搬已停容器。其dcat函数等价于在服务容器调用已安装模拟入口。

每个用例在同一Bash终端按 H → I → J → K → L 执行。请复制文件内容到当前终端；不要用新的 bash 子进程丢掉 NAME/OUT 和 dcat 函数。H创建独立OUT并校验请求SHA，采本项基线；I执行show/inject，J手工curl故障请求及query，K执行clean和恢复curl，L做恢复一致性检查。L的三栏显示可省截图，恢复核对仍执行，O格填结论。

每阶段4 token完成后才发8 token。B8为每档一次八题请求，按choice index对齐；视觉每次请求前reset_encoder_cache并调用chat/completions。只有NONFINITE_RESULT可按非有限现象记录，其他失败停止该项。不得在故障阶段插入NLL/PPL测量或额外健康推理。

A→M（开启）；B→N（故障+query）；D→P（clean+恢复）。旧C→O截图仅保留O7/O8，其余填写恢复结论；不需要新增C图。

## 每项命令索引

|库行/能力|公开名|配置|文件目录|M/N/P行号|
|---|---|---|---|---|
|2|weight.requant_bias|text|[commands/row2](commands/row2)|截图清单 7|
|3|activation.swiglu_precision|text|[commands/row3](commands/row3)|截图清单 8|
|6|rope.position_clip|8k|[commands/row6](commands/row6)|截图清单 11|
|7|mlp.contribution_loss|text|[commands/row7](commands/row7)|截图清单 12|
|9|quant.saturation|text|[commands/row9](commands/row9)|截图清单 14|
|10|quant.batch_scale_crowding|b8|[commands/row10](commands/row10)|截图清单 15|
|11|quant.activation_requant|text|[commands/row11](commands/row11)|截图清单 16|
|12|lm_head.vocabulary_collapse|text|[commands/row12](commands/row12)|截图清单 17|
|14|kv.key_quant.fp8_coarse.head_post|text|[commands/row14](commands/row14)|截图清单 19|
|15|attention.alias_write_loss|text|[commands/row15](commands/row15)|截图清单 20|
|16|vision.compute_precision|vision|[commands/row16](commands/row16)|截图清单 21|
|17|vision.spatial_padding|vision|[commands/row17](commands/row17)|截图清单 22|
|18|norm.output_gain|text|[commands/row18](commands/row18)|截图清单 23|
|19|lm_head.accumulation_precision|text|[commands/row19](commands/row19)|截图清单 24|
|20|projection.input_buffer_swap|text|[commands/row20](commands/row20)|截图清单 25|
|21|weight.scale_corruption|text|[commands/row21](commands/row21)|截图清单 26|
|22|rope.position_row_swap|text|[commands/row22](commands/row22)|截图清单 27|
|23|projection.nonfinite|text|[commands/row23](commands/row23)|截图清单 28|
|24|sampling.noise_bias|text|[commands/row24](commands/row24)|截图清单 29|
|26|attention.destination_misdirect|text|[commands/row26](commands/row26)|截图清单 31|
|30|norm.variance_under|text|[commands/row30](commands/row30)|截图清单 35|
|31|quant.scale_transfer_corruption|text|[commands/row31](commands/row31)|截图清单 36|
|32|vision.input_quant|vision|[commands/row32](commands/row32)|截图清单 37|
|35|attention.denominator_proxy|text|[commands/row35](commands/row35)|截图清单 40|
|37|quant.rounding_bias|text|[commands/row37](commands/row37)|截图清单 42|
|38|comm.allreduce_quant.native|communication|[commands/row38](commands/row38)|截图清单 43|
|39|matmul.accumulation_range|text|[commands/row39](commands/row39)|截图清单 44|
|40|kv.misdirect.in_block|text|[commands/row40](commands/row40)|截图清单 45|
|41|kv.tail_corruption|text|[commands/row41](commands/row41)|截图清单 46|
|G1|weight.zero|text|[commands/rowG1](commands/rowG1)|通用能力 6|
|G2|activation.nan|text|[commands/rowG2](commands/rowG2)|通用能力 7|
|G3|kv.nan|text|[commands/rowG3](commands/rowG3)|通用能力 8|
|G4|logits.inf|text|[commands/rowG4](commands/rowG4)|通用能力 9|

## 命令展开示例（库行40）

### H
```bash
set -o pipefail
set -o noclobber
: "${KIT:?先执行说明表初始化}" "${URL:?等待服务就绪地址}" "${SESSION:?先初始化会话}"
export NAME=kv.misdirect.in_block
export OUT="$SESSION/row40-$(date +%s%N)"
mkdir "$OUT" &&
printf '%s  %s\n' '8b7e7b1396b1340eafea71ba27bf90a274d275c78f128bc31de8ea0ad51b87d5' "$KIT/requests/$NAME-4.json" '932a99f72591e258aee7ef51fdf055eb7576ea87a5ef4d26ee7faed22d039254' "$KIT/requests/$NAME-8.json" | sha256sum -c - &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/baseline-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/baseline-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/baseline-8.json" > /dev/null
```

### I
```bash
dcat "show $NAME" &&
dcat "inject $NAME"
```

### J
```bash
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/fault-4.json" &&
jq -e '(.status == "NONFINITE_RESULT") or ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/fault-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/fault-8.json" &&
jq -e '(.status == "NONFINITE_RESULT") or ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/fault-8.json" > /dev/null &&
jq '{status:(.status // "OK"), error:.error, reason:.reason, choices:((.choices // []) | sort_by(.index) | map({index,text:(.text // .message.content),finish_reason}))}' "$OUT/fault-8.json" &&
dcat "query $NAME"
```

### K
```bash
dcat "clean $NAME" &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-4.json" "$URL/v1/completions" > "$OUT/restored-4.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/restored-4.json" > /dev/null &&
curl -sS --max-time 900 -H 'Content-Type: application/json' --data-binary @"$KIT/requests/$NAME-8.json" "$URL/v1/completions" > "$OUT/restored-8.json" &&
jq -e '(.status != "NONFINITE_RESULT") and ((.choices | type) == "array" and (.choices | length) > 0)' "$OUT/restored-8.json" > /dev/null &&
jq '{status:(.status // "OK"), error:.error, reason:.reason, choices:((.choices // []) | sort_by(.index) | map({index,text:(.text // .message.content),finish_reason}))}' "$OUT/restored-8.json"
```

### L
```bash
jq -nr --slurpfile b "$OUT/baseline-8.json" --slurpfile f "$OUT/fault-8.json" --slurpfile r "$OUT/restored-8.json" 'def answer($x;$i): if $x.status == "NONFINITE_RESULT" then "NONFINITE_RESULT: " + (($x.error // $x.reason // "") | tostring) else ([ $x.choices[] | select(.index==$i) | (.text // .message.content) ][0] // "缺少该choice") end;
(["index","基线","故障","恢复"], ($b[0].choices | sort_by(.index) | .[] | .index as $i | [$i,answer($b[0];$i),answer($f[0];$i),answer($r[0];$i)])) | @tsv' &&
(for N in 4 8; do
  jq -eS 'if ((.choices | type) == "array" and (.choices | length) > 0) then .choices | sort_by(.index) | map({index,text:(.text // .message.content),token_ids,finish_reason}) else error("NO_VALID_CHOICES") end' "$OUT/baseline-$N.json" > "$OUT/compare-baseline-$N.json" &&
  jq -eS 'if ((.choices | type) == "array" and (.choices | length) > 0) then .choices | sort_by(.index) | map({index,text:(.text // .message.content),token_ids,finish_reason}) else error("NO_VALID_CHOICES") end' "$OUT/restored-$N.json" > "$OUT/compare-restored-$N.json" &&
  cmp "$OUT/compare-baseline-$N.json" "$OUT/compare-restored-$N.json" &&
  printf '%s token：clean 后回答和 token 记录一致\n' "$N" || exit 1
done)
```

## 保存与判断

原始请求不改，所有阶段退出码均需检查。clean后比较text或message.content、接口提供的token_ids、finish_reason；chat响应没有token_ids时不宣称token-ID逐位相等。基线与恢复相同才记录恢复通过。finish_reason=length是短输出到上限，变化不自动等于答案错误。

Excel说明原文另存于Excel-说明表-原文导出.md；其中“未开始”“138格”是保存时的旧计划。当前为33项、105个必需位置与2张保留C图。