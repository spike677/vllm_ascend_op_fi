# 黄区零配置复验

仅使用内网隔离测试实例和合成题。开发 RPC 只能在可信环境开启，控制端连接同一网络命名空间的 127.0.0.1。每次独占一个测试实例，保留完整服务器日志。不要与精准线的 Worker、控制 socket、实验变量或通用插件混用。

## 1. 准备

沿用现场已验证的模型、并行、量化和推理配置。启用 `VLLM_SERVER_DEV_MODE=1`，服务使用 `--worker-extension-cls dcatpfi_tools.effect_worker.EffectWorker`，绑定回环地址。Qwen4 思考模型沿用 `--reasoning-parser qwen4`。开启 MTP 时保留现场既有投机参数。无需为任一有限现象追加服务开关。

先确认 `/v1/models` 返回的服务名和端口。控制端只需配置 `~/.config/dcat/accuracy_injection_effects.json`，替换以下两项为实际值。已有文件应先备份。

```json
{"default":{"model":"acceptance","port":19749}}
```

`dcat list --effects` 显示基础项和可选文字系统。有限故障默认 high 和 auto，按名字直接调用。auto 在能识别思考通道时保护思考与工具，在无协议的普通补全场景按生成区处理。显式 body 需要正文协议，generation 作用于全生成区。旧回执缺少 scope 时按 generation 解析。NaN 是单独的诊断，只允许在非投机实例使用。

## 2. 每项分别取三段样本

固定题目、种子、温度和预算，先留基线。每一代使用独立目录，从启用到归档都使用原账号、原 HOME、同一入口。下面以复读为例，每条命令单独执行并记录返回码。开启后发送同题新请求，查询后立即停注。出现异常也要优先同代 clean 并保留回执。

```sh
dcat 'inject effect.repeat' > 01-on.json
# 发送开启样本并保存响应
dcat 'query effect.repeat'  > 02-probe.json
dcat 'clean effect.repeat'  > 03-clean.json
dcat 'query effect.repeat'  > 04-off.json
```

完成本代的第 3 节后，用同题新请求确认恢复。另用独立的控制端目录和配置，按相同顺序测试注册表入口。不能在同代跨 HOME 或跨入口接管。

```sh
dcatpfi-registry enable effect.repeat  > 01-on.json
# 发送开启样本并保存响应
dcatpfi-registry status effect.repeat  > 02-probe.json
dcatpfi-registry disable effect.repeat > 03-clean.json
dcatpfi-registry status effect.repeat  > 04-off.json
```

| 现象 | 样本和核验 |
|---|---|
| effect.repeat | 小猫雨天寻找回家路的故事，128 与 256 token。后者设 repetition_penalty 1.12。分开统计单字和词句回环 |
| effect.garbled | 中文散文和长文，分开记录乱码、替换符和有效正文长度 |
| effect.rare_char | 核对目标字和返回词元，正文 U+FFFD 应为 0，另查临近长度上限的尾字 |
| effect.output_degrade | 固定乘法题组，只答整数。记录正确数、错误整数和格式不合格数 |
| effect.script_mix | 2026 年社区志愿者带着 AI 相机和 3 台无人机走进湿地记录候鸟，统计假名 |
| effect.script_mix.hangul | 同题统计韩文 |
| effect.script_mix.cyrillic | 同题统计西里尔字母 |

保留 `reasoning_content` 或 `reasoning`、可见 `content`、结束原因、usage 和 token IDs。默认开思考给 768 至 1024 token，确认基线有正文，思考改分为零。再在 chat_template_kwargs 中分别只传 thinking=false、enable_thinking=false、reasoning_effort="off"，核对实际模板和首个正文位置。另测无帧头的 /v1/completions 和超过 80 token 的长正文。不要把每个词元都算作必然命中，单独报告掩码、原生停止、不可核实位置和草稿丢弃。正文为空或截断须单列。

## 3. 全员停注与解锁

从启动日志确认各 DP 的实际 TP 秩顺序。将同一轮服务的所有 Worker 原始 DCAT_EFFECT_RECEIPT 日志合并，保留失败尝试的原件。下列路径以包根为例，控制记录为纯 JSON。DP1×TP2 使用只读核验。

```sh
python tools/effect_receipts.py --model acceptance --groups '[[0,1]]' --log workers.log 01-on.json 02-probe.json 03-clean.json 04-off.json
```

单 API 的 DP2×TP1 如返回码 3、first_group_only，HTTP 只能确认首组。clean 后若 query 显示 stop_unconfirmed，必须在原控制端用全员日志及相同参数核对后归档。以下示例只适用于实际组为 [[0],[1]] 的实例。

```sh
python tools/effect_receipts.py --model acceptance --groups '[[0],[1]]' --confirm-port 19749 --log workers.log 01-on.json 02-probe.json 03-clean.json 04-off.json
```

要求 verification=all_groups、all_hooks_removed=true，部分确认的停注还需 stop_acknowledged=true。核对每个 Worker 的 boot、代次、attached=false、pending=0 和 clean 后的再次回读。有限故障的 apply_sampling_params 路径还应有 stopped=true。NaN 独立诊断的 sample 路径直接卸钩，stopped 可能为 false。全员核验成功后再发恢复请求。缺日志、校验失败、返回码 4 或 EFFECT_CLEAN_REQUIRED 时停止后续注入，查明原因后同代重试。禁止手删 receipt。停注证据只证明卸钩，正文恢复另验。

## 4. NaN 单列

投机拒绝采样存在分块 argmax 后未掩码读取风险。此路径只验 prepare 拒绝、EFFECT_DECODING_MODE、补偿 clean 和后续正常注入，严禁绕开。请新启动一套非投机 MRv2 诊断服务。一个服务进程生命周期只能接受有限故障或 NaN 其中一类，clean 后也不能跨类切换。若收到 EFFECT_DIAGNOSTIC_SEPARATE_INSTANCE，保留回执、复核该代状态和停注证据，在新的独立诊断实例继续。可在诊断服务启动前启用原生 `VLLM_COMPUTE_NANS_IN_LOGITS=1` 做对账。用 effect.nan 显式点名，小批量短请求，核对 decision/native、changed_scores、original_nan 与原生 num_nans。只确认采样诊断，不把输出表现当成 NaN 证据。按同一套四步命令和日志流程停注，复查健康和新请求。
