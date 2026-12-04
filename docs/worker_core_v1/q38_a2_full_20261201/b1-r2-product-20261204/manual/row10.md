# 库行 10：quant.batch_shared_scale

profile：`text_1024_batch8_tokens4`。候选演练命令；通过状态以 r2 证据清单为准。

一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。

```sh
OUT=/opt/dcatpfi-r2/evidence/manual-row10-$(date +%s)
mkdir -p "$OUT"
cat > "$OUT/request.json" <<'JSON'
{
  "model": "acceptance",
  "prompt": [
    "What is 2 + 2? Reply with only the number.",
    "Sort 3, 1, 2 in ascending order. Reply with only the numbers.",
    "What is 8 + 10? Reply with only the number.",
    "Reverse the letters in cat. Reply with only the reversed word.",
    "How many even integers are there from 1 through 16 inclusive? Reply with only the number.",
    "How many even integers are there from 1 through 18 inclusive? Reply with only the number.",
    "How many even integers are there from 1 through 20 inclusive? Reply with only the number.",
    "How many even integers are there from 1 through 22 inclusive? Reply with only the number."
  ],
  "temperature": 0,
  "seed": 42,
  "max_tokens": 4
}
JSON
sha256sum "$OUT/request.json"
```

**故障模式**

```sh
dcat "show quant.batch_shared_scale"
```

**基线回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: text/plain' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/baseline.txt"
```

**注入命令**

```sh
dcat "inject quant.batch_shared_scale"
```

**故障回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: text/plain' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/fault.txt"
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
  -H 'Content-Type: application/json' -H 'Accept: text/plain' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/health.txt"
```

**最终审计**

```sh
curl --silent --show-error --fail --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" http://localhost/audit > "$OUT/audit.json"
jq '.ranks | map({rank,leases,owners,bindings,wrappers})' "$OUT/audit.json"
cmp "$OUT/baseline.txt" "$OUT/health.txt"
```

截图：故障模式、inject、npu-smi、回答对比、clean 和审计。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。

此项没有 NLL/PPL 测量；不以短文本或 4-token 测量冒充本 profile 的效果。采样项另核对采样证据。
