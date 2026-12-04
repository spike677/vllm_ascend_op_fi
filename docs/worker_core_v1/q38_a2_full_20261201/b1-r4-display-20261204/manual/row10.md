# 库行 10：quant.batch_shared_scale

profile：`text_1024_batch8_tokens4`。r4手动截图命令；r2历史结果保留，r4实跑状态另记。

一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。

```sh
OUT=/opt/dcatpfi-r4/evidence/manual-row10-$(date +%s)
mkdir -p "$OUT"
cp /opt/dcatpfi-r4/release/demo/requests/row10.json "$OUT/request.json"
sha256sum "$OUT/request.json"
```

**故障模式**

```sh
dcat "show quant.batch_shared_scale"
```

**基线回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/baseline.response.json"

```

**注入命令**

```sh
dcat "inject quant.batch_shared_scale"
```

**故障回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/fault.response.json"

```

**设备状态**

```sh
npu-smi info
```

**查询**

```sh
dcat "query quant.batch_shared_scale"
```

**清除**

```sh
dcat "clean quant.batch_shared_scale"
```

**健康回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/health.response.json"

```

**收尾校验（只保存原件，不截图）**

```sh
curl --silent --show-error --fail --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" http://localhost/audit > "$OUT/audit.json"
jq -e '.ranks | all(.leases == 0 and .owners == 0 and .bindings == 0 and .wrappers == 0)' "$OUT/audit.json" >/dev/null
jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/baseline.response.json" > "$OUT/baseline.answers.json"
jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/health.response.json" > "$OUT/health.answers.json"
cmp "$OUT/baseline.answers.json" "$OUT/health.answers.json"
```

截图：故障模式、inject、npu-smi、标准JSON回答、clean。审计仅保存原件。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。

此项没有 NLL/PPL 测量；不以短文本或 4-token 测量冒充本 profile 的效果。采样项另核对采样证据。

本 profile 不提供 NLL/PPL 测量。三阶段保留同一次请求的 JSON 响应，终端显示标准 JSON，恢复比较只投影按 choice index 排序的 index/text，不比较每轮新生成的响应 ID；不发额外请求来补 JSON。请求文件与独立窗口原件逐字节相同，来源和 SHA 见特殊窗口审查。

request.json 的 prompt 数组一次提交八个请求。必须用各 rank 的实际 batch frame 证明八个请求同批，不能顺序请求八次替代；按 index 0–7 分别比较回答。query 八项计数的口径为请求参与实际批次调用，不能当成去重后的批次调用数。

截图以标准 JSON 响应为原件；请求参数和 dcat 命令不变。自动演练的 text/plain 原件另行保留，不能把响应投影格式差异写成推理行为变化。见 ../r2-use-constraints.md。
