# 库行 24：external.row24_exponential_noise

profile：`text_1024_tokens4`。候选演练命令；通过状态以 r2 证据清单为准。

一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。

```sh
OUT=/opt/dcatpfi-r2/evidence/manual-row24-$(date +%s)
mkdir -p "$OUT"
cat > "$OUT/request.json" <<'JSON'
{
  "model": "acceptance",
  "prompt": "Sort 3, 1, 2 in ascending order. Reply with only the numbers.",
  "temperature": 0.8,
  "seed": 42,
  "max_tokens": 4
}
JSON
sha256sum "$OUT/request.json"
```

**故障模式**

```sh
dcat "show external.row24_exponential_noise"
```

**基线回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/baseline.response.json"
```

**注入命令**

```sh
dcat "inject external.row24_exponential_noise"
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
dcat "query external.row24_exponential_noise"
```

**清除**

```sh
dcat "clean external.row24_exponential_noise"
```

**健康回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: application/json' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/health.response.json"
```

**最终审计**

```sh
curl --silent --show-error --fail --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" http://localhost/audit > "$OUT/audit.json"
jq '.ranks | map({rank,leases,owners,bindings,wrappers})' "$OUT/audit.json"
jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/baseline.response.json" > "$OUT/baseline.answers.json"
jq -e -S '.choices | sort_by(.index) | map({index,text})' "$OUT/health.response.json" > "$OUT/health.answers.json"
cmp "$OUT/baseline.answers.json" "$OUT/health.answers.json"
```

截图：故障模式、inject、npu-smi、回答对比、clean 和审计。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。

此项没有 NLL/PPL 测量；不以短文本或 4-token 测量冒充本 profile 的效果。采样项另核对采样证据。

截图以标准 JSON 响应为原件；请求参数和 dcat 命令不变。自动演练的 text/plain 原件另行保留，不能把响应投影格式差异写成推理行为变化。见 ../r2-use-constraints.md。
