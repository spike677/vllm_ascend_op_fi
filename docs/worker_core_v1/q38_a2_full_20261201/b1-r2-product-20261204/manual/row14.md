# 库行 14：external.row14_int8_token_post

profile：`text_1024_tokens4`。候选演练命令；通过状态以 r2 证据清单为准。

一次安装配置 PATH 后，不需要 source 逐行 env。下列 OUT 只指定原件保存位置，不参与 dcat 路由。

```sh
OUT=/opt/dcatpfi-r2/evidence/manual-row14-$(date +%s)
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

**故障模式**

```sh
dcat "show external.row14_int8_token_post"
```

**基线回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: text/plain' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/baseline.txt"
```

**测量基线**

```sh
dcatpfi-effect baseline external.row14_int8_token_post --output "$OUT/measurement-baseline.json"
```

**注入命令**

```sh
dcat "inject external.row14_int8_token_post"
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

**测量故障**

```sh
dcatpfi-effect measure external.row14_int8_token_post --output "$OUT/measurement-measure.json"
```

**查询**

```sh
dcat "query external.row14_int8_token_post"
```

**清除**

```sh
dcat "clean external.row14_int8_token_post"
```

**健康回答**

```sh
curl --silent --show-error --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" \
  -H 'Content-Type: application/json' -H 'Accept: text/plain' \
  --data-binary @"$OUT/request.json" http://localhost/v1/completions | tee "$OUT/health.txt"
```

**NLL / PPL 七项摘要**

```sh
dcatpfi-effect report external.row14_int8_token_post --output "$OUT/measurement-report.json"
```

**最终审计**

```sh
curl --silent --show-error --fail --unix-socket "$(jq -r '.services[0].endpoints.inference.path' /run/dcatpfi/current/index.json)" http://localhost/audit > "$OUT/audit.json"
jq '.ranks | map({rank,leases,owners,bindings,wrappers})' "$OUT/audit.json"
cmp "$OUT/baseline.txt" "$OUT/health.txt"
```

截图：故障模式、inject、npu-smi、回答对比、NLL/PPL、clean 和审计。命令失败时保留原件，已注入的按标准 clean；恢复未证明时停止新流量，不继续下一行。

32-token 回答属于沿用 r1 的研究演示；原 4 题测量每题 4 token，不扩大登记资格。
