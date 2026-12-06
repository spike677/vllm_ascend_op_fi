# B.3-rc1 文本截图手册（发布前草稿）

冻结后以发布目录内的 `screenshot-ready.json` 为准。每个可用项以清单里的 c21/c22 实测或有明确字节证明的迁移记录为准，均走 dcat/CFE 日常入口；验收登记另行补做。命令仍是 list / show / inject / query / clean，名称使用本目录的新名清单。

## 1. 服务与目录

负责人通知启动后，使用发布包记录的文本启动配置。文本服务使用 A2 卡 2/5、Qwen3.8 W8A8、0.26、TP2、eager、8192 容量和 daily 模式；关闭 logits 采集。B.2 服务和文件保留。启动完成后记录实际容器名，进入同一 shell：

```bash
export B3_CONTAINER=<本轮截图容器名>
export KIT=<解压后的文本rc1目录>
export URL=http://127.0.0.1:18949
set -o pipefail
# 蓝区模拟入口，经过实际 CFE 与 registry；不覆盖 B.2 的 dcat 文件。
dcat() { docker exec -it "$B3_CONTAINER" python -m dcatpfi_tools.dcat_compat "$@" --cfe /evidence/b3.cfe --registry-cli dcatpfi-b3-registry; }
dcat "list fault"
```

截第一张：服务就绪与列表。只使用 `screenshot-ready.json` 中的名字；list 是能力目录，不表示其他 profile 已在 rc1 上完成截图检查。

## 2. 每项操作

将 NAME 换成清单里的新名。请求文件已经包含本项实际触发输入和参数，包括采样温度、长前缀；不手工删减。

```bash
NAME=norm.output_gain
OUT="$HOME/b3-screenshots/$(date +%Y%m%d-%H%M%S)-$NAME"
mkdir -p "$OUT"
dcat "show $NAME"
curl -fsS "$URL/v1/completions" -H 'Content-Type: application/json' \
  --data-binary @"$KIT/requests/$NAME.json" | tee "$OUT/baseline.json" \
  | jq '{status:(.status // "OK"),choices:[.choices[]? | {index,text,finish_reason}]}'
```

截图：未注入回答。保存原件，后面故障和恢复使用同一个请求文件。

```bash
dcat "inject $NAME"
```

A 图：show 的名称、作用和位置，加 inject 的已完成回显。

```bash
curl -fsS "$URL/v1/completions" -H 'Content-Type: application/json' \
  --data-binary @"$KIT/requests/$NAME.json" | tee "$OUT/fault.json" \
  | jq '{status:(.status // "OK"),choices:[.choices[]? | {index,text,finish_reason}]}'
dcat "query $NAME"
```

B 图：故障回答和 query 的请求数、调用数、失败数。若返回 `NONFINITE_RESULT`，截实际结构化结果；不要将其写成乱码回答。`finish_reason=length` 只表示达到 8-token 上限，效果要与本项基线对比。

```bash
dcat "clean $NAME"
curl -fsS "$URL/v1/completions" -H 'Content-Type: application/json' \
  --data-binary @"$KIT/requests/$NAME.json" | tee "$OUT/restored.json" \
  | jq '{status:(.status // "OK"),choices:[.choices[]? | {index,text,finish_reason}]}'
python3 - "$OUT" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);a=json.loads((p/'baseline.json').read_bytes());b=json.loads((p/'restored.json').read_bytes())
def answer(x):return [(c['index'],c.get('text'),c.get('token_ids'),c['finish_reason']) for c in x.get('choices',[])]
assert a.get('choices') and b.get('choices') and answer(a)==answer(b),'恢复回答不一致，停止下一项'
print('恢复回答与基线一致')
PY
```

D 图：clean 已完成、恢复回答，以及一致性结果。完成后再换下一项。每项的请求文件、原始响应及命令详情都保留。

## 3. 效果表

截图效果以清单列出的“回答变化”或“非有限 logits”展示。日常检查没有运行完整 logits 采集，不能把回答恢复写成完整 logits 的新证明；完整逐位回归另在回归报告里列出。

需要 NLL/PPL 时单独用 `dcatpfi-b3-effect`，基线、measure、report 使用同一新目录。它会增加耗时，不是此次截图主流程。不要把 B.2 的 effect 命令或旧名称直接套到 B.3。

## 4. 本次范围

本次只发布文本截图基线。第26行仅在c22全部验证通过时纳入，具体以screenshot-ready.json为准。B8、8K、通信、视觉与资格登记后续继续。截图结束告知负责人，再释放本截图服务并恢复验证队列。
