# M3 执行记录

按 PLAN v1.3：M2 双镜像回归收尾后，用真实 Qwen4 模型依次验证共享 DQ、权重、激活/Norm、logits、QSA 主/indexer KV、GDN、router。`profile=qwen4` 历史参数仅表示镜像；本轮启动另加 `--model qwen4`，记录 config SHA 和只读制品身份。

## 共享 DQ 候选

产品提交 `63630858`，候选 `p3-core-m3-r2-20261211`，源码清单 `b1b6805fd114183d15fb0f20dbe6736f6961e65a1ef9c380872c7a4f4989dffc`。CPU 931 项、零失败、4 项留给服务环境；两镜像的安装检查均通过，细项见候选 identity JSON。r1 仅在 Windows 临时文件测试夹具上失败，没有生成可用包。

新增共享 prepared-input 账本，使用原量化数学，只生成一次私有量化包；主投影消费完整包，indexer 消费同一存储的合法前缀。按 owner、代际、步骤、请求集合和消费者校验；要求完整消费者组，缺读者记失败。算子只执行一次，数值证明失败不会重放算子。源输入和共享原包不原地改写。账本预算为 64 MiB/64 条，不将临时算子内存计成固定预算。

源码绑定限定已核对的 QSA 类、两个 helper 的文件 SHA、实际 main/indexer 对象和 INT8 quant method；fused projection/MXFP8 保持需要独立表示适配。CPU 通过不等于 Qwen4 实机通过。

## w43 暴露的控制问题

r5 新镜像在权重 enable 时超过宿主 30 秒 RPC 等待；两个 rank 的后续原件显示权重已写、尚未消费，服务保持隔离。原始返回缺少 calibration，旧控制工具又读取 `reply['inject']` 导致 KeyError。w43 原件完整保留，不能记为恢复通过。

候选修正：整数效果统计不再在全量 INT8 张量上调用 NaN/Inf 检查；整数不存在这些值，统计语义不变。bootstrap/enable/clean/rollback 的 RPC 上限为 180 秒，其他仍为 30 秒；超时显式给出动作和期限，不自动重试，隔离规则不变。工具在缺 calibration 时保留首个失败并结束实例，不虚构恢复基线。

保护的 `reviewed_component_readers.py`、`runner_control.py`、`request_state_reset.py`、`daily_recovery.py` 与 r8f 逐字节一致，Native 不变。尚未登记资格、打标签或切换 LATEST。
