# 可选效果测量工具（开发候选）

本目录单独构建 `dcatpfi-effect` wheel。它不修改三个产品 wheel，不注册普通 dcat 动词，也不安装许可或正式登记。当前 CPU 验证不代替 A2 实测；正式交付以 P5-B.1 索引为准。

## 可信部署接线

只在无用户流量的独占测量窗口启用。部署方把 `dcatpfi_effect.worker.EffectWorkerExtension` 组合到自己的 Worker 扩展，并在现有 authority 的鉴权回调中，仅对部署操作员允许 `optional_effect_measurement`。普通请求不能选择操作员身份，CLI JSON 不接受身份字段。

可信宿主构造 `dcatpfi_effect.host.MeasurementSession`：

- `clients`：已由部署建立的精确命名机制 → 正式 `ProductClient` / 持久区客户端，不临时修改登记。
- `rpc`：复用现有 `collective_rpc`，向全部 rank 调用 `dcatpfi_effect_control`，逐 rank 保留原始回包。参数由测量会话提供；返回 Worker 扩展的 `ok/result` 数组。
- `send(client, question, sampling)`：在 `with client.request():` 内通过原推理 API 发送一个请求；使用 `question['prompt']` 和原样 sampling，返回真实 choice，包含 `text`、`prompt_token_ids`、`finish_reason`。不得伪造 token 或在宿主重算模型。
- `exclusive()`：部署持有的独占上下文，必须先停止普通流量并排空，再允许测量，结束后才恢复流量。仅测量工具的进程锁不能替代这项部署约束。
- `authorize_operator`：用 Unix peer credentials 验证部署操作员；不能接受普通用户。
- `operator`：现有 Worker authority 认可的部署操作员，不能来自请求 JSON。
- `implementation_sha256`：实际安装的产品身份，不使用任意占位值。

部署创建仅操作员可访问的 Unix socket（0600），接受连接后调用 `dcatpfi_effect.transport.serve_connection(connection, session)`。socket 生命周期仍归部署。CLI 不创建服务、不开端口、不创建权限。

导入包本身不加载 torch、模型或观测器；安装观测器前先鉴权。每个 rank 最多保留 128 MiB 原始向量，只在内存内比较，收尾清空。输出只有标量、形状、SHA、文本和控制证据。参考强制 decode 是单独的测量请求，会让该请求使用基线 token 继续；这轮不请求 API logprobs，避免把原采样概率写给另一个 token。常规基线/故障/健康请求不替换采样结果。

## 原4题验证与8题扩展

```sh
export DCAT_EFFECT_SOCKET=/run/dcatpfi-effect/operator.sock
dcatpfi-effect baseline 18.api_half --output effect-18-baseline.json
dcat "inject 18.api_half"
dcatpfi-effect measure 18.api_half --output effect-18-measure.json
dcat "query 18.api_half"
dcat "clean 18.api_half"
dcatpfi-effect report 18.api_half --output effect-18-report.json
# extension8：另起同样的三个测量命令，均指定 --suite extension8，保存独立文件。
```

默认 `validation4`，沿用旧效果表的4题、temperature=0、seed=42、生成4 token；题目清单与SHA保留旧值。`extension8` 单独运行、单独输出与汇总，不能用其汇总对照旧4题表。baseline 命令采 baseline/repeat1；负责人另用 dcat inject 开启后，measure 采 fault/fault_tf；dcat clean 完成后，report 采 off/health、释放观测器并汇总。工具只读产品状态，从不调用 enable、disable、detach 或许可操作。各阶段按题顺序串行发送。

与旧表比较调用 `dcatpfi_effect.comparison.exact_validation(current_record, historical_record)`。先核对原4题、机制、每个 rank 的参考 token/真实 prompt、逐位置前缀，再精确比较完整 logits SHA、标量和汇总，容差为0。差异输出 `MISMATCH_REQUIRES_INVESTIGATION`，禁止改算法凑数。API prompt-NLL 属于另一项 prefill 测量，本包没有采它，不将其列为已完成的对照。

ΔNLL/PPL 使用原工具的同前缀参考强制 decode 算法，排除位置0。KL/JS、top1、排名、相对L2、非有限值、分歧位置、文本变化和答案对比均保留原算法。不做 E1–E4 分级。非有限 logits 时 NLL/PPL/KL 为 null 并附原因；API 不能序列化非有限响应时也不伪造回答，记录测量失败，清理本测量观测器；故障仍由独立 dcat clean 执行原恢复流程。

## 失败与恢复

hook 只捕获测量产生的异常，返回原输入算子已经算出的输出，不重放算子；首次失败保存到固定控制边界。一 rank 测量失败使整次测量失败，不把另一 rank 的成功当成通过。测量失败只 suspend/close 本工具观测器，释放内存，不触碰产品 binding、owner 或恢复区。demo.sh 的独立 EXIT 清理负责执行 dcat clean；测量失败不会挡住它。两条命令之间观测器挂钩保持静默，不收集 dcat 的产品金丝雀。部署必须独占演示服务，并在退出、操作员断线或测量超时后调用可信 session.abort() 释放尚未 report 的基线向量。持有基线期间不允许换 owner、机制或题目集合；这类请求拒绝，不关闭别人的会话。任何产品恢复失败由原 recovery_required/readiness 处理。

完整输出 JSON 打印 SHA256；文件已存在时拒绝覆盖。部署还应保存服务端失败回执，避免客户端断线丢失诊断。A2 三项验证、最终独立安装和包SHA尚待 P5-B 完成后的合并窗口。
