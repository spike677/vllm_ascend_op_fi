> 2026-12-04 勘误：以下为 r3 路径的后续截图命令；r2 现场任务保持原执行顺序，不据此中途切换。

# 库行 30：18.variance_under4

原件目录 `row-18-18_variance_under4` 仅为历史错标路径；本机制属于库行 30。另一档见 row30-over4.md。

profile：`text_1024_tokens4`。手动截图命令；当前实跑结果单独记录，不把既有证据写成此次截图完成。

一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。

```sh
OUT=/opt/dcatpfi-r3/evidence/manual-row30-under4-$(date +%s)
mkdir -p "$OUT"
cat > "$OUT/request.json" <<'JSON'
{
  "model": "acceptance",
  "prompt": "Sort 3, 1, 2 in ascending order. Reply with only the numbers.",
  "temperature": 0,
  "seed": 42,
  "max_tokens": 32
}
JSON
sha256sum "$OUT/request.json"
```


## 准备与校验（不截图）

先执行上面的请求准备块。下面只定义收尾校验函数，不会提前调用推理；健康回答和 clean 截图完成后，再回到本节执行 `verify_row_restoration`。这部分的 jq/cmp 不放进截图。

```sh
verify_row_restoration() {
  jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/baseline.response.json" > "$OUT/baseline.answers.json" &&
  jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/health.response.json" > "$OUT/health.answers.json" &&
  cmp "$OUT/baseline.answers.json" "$OUT/health.answers.json" &&
  curl --silent --show-error --fail --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock http://localhost/audit > "$OUT/audit.json" &&
  jq -e '.ranks | length == 2' "$OUT/audit.json" >/dev/null &&
  jq -e '.ranks | all(.leases == 0 and .owners == 0 and .bindings == 0 and .wrappers == 0)' "$OUT/audit.json" >/dev/null
}
```

## 截图命令

**故障模式**

```sh
dcat "show 18.variance_under4"
```

**基线回答**

```sh
curl --silent --show-error --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/baseline.response.json"
```

**测量基线**

```sh
dcatpfi-effect baseline 18.variance_under4 --output "$OUT/measurement-baseline.json"
```

**注入命令**

```sh
dcat "inject 18.variance_under4"
```

**故障回答**

```sh
curl --silent --show-error --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/fault.response.json"
```

**设备状态**

```sh
npu-smi info
```

**测量故障**

```sh
dcatpfi-effect measure 18.variance_under4 --output "$OUT/measurement-measure.json"
```

**查询**

```sh
dcat "query 18.variance_under4"
```

**清除**

```sh
dcat "clean 18.variance_under4"
```

**健康回答**

```sh
curl --silent --show-error --unix-socket /opt/dcatpfi-r3/evidence/text-current/sockets/inference.sock \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/health.response.json"
```

**NLL / PPL 七项摘要**

```sh
dcatpfi-effect report 18.variance_under4 --output "$OUT/measurement-report.json"
```

**恢复证明**

不再单独截审计。以上 clean 简要回显显示字节恢复、金丝雀一致、两 rank 资源是否为零；完整审计保存在 clean JSON 内 audit.original 指向的文件，SHA 同时保留。出现“恢复未证实”就停止下一项并保留原件。

截图：故障模式、inject、npu-smi、基线/故障/恢复三张回答、NLL/PPL 和 clean。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。

32-token 回答属于沿用 r1 的研究演示；原 4 题测量每题 4 token，不扩大登记资格。

截图以标准 JSON 响应为原件；请求参数和 dcat 命令不变。自动演练的 text/plain 原件另行保留，不能把响应投影格式差异写成推理行为变化。使用约束见 ../r2-use-constraints.md。
