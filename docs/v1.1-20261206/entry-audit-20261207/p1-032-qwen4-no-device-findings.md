# P1：0.32 与 Qwen4 参考镜像的无设备结果

> 2026-12-08 Q1 更新：本文保留 P1 时点记录；目标现为124官方Qwen4镜像，黄区任务暂停。旧“等待黄区身份”“0.32/V1 ca66”安排已被替换；当前事实、审批边界及Q1–Q5顺序以 [Q1报告](q1-qwen4-report-20261208.md) 为准。

2026-12-08。ca63、ca64 原包分别安装；无模型、无设备映射、无注入、无现场绑定。检查程序退出 0 表示完成收集，不表示兼容通过。

|镜像|ca63 / ca64 的 15 条源码守卫|kit-a5|实际版本|
|---|---|---|---|
|v0.32.0rc1，config ID d5492ecf…|均为 MATCH 2、DRIFT_ACCEPTABLE 2、DRIFT_REJECTED 11|导入通过；未证明真实采集|vLLM 0.32.0+empty、vllm-ascend 0.32.0rc1|
|Qwen4 公开参考镜像，config ID 0e8b443d…|均为 DRIFT_ACCEPTABLE 1、DRIFT_REJECTED 13、SOURCE_MISSING 1|IMPORT_UNPROVEN，找不到 vllm.entrypoints.launchers.cli_args|vLLM 0.1.dev1+g65ada0c40.empty、vllm-ascend 0.1.dev7496+g1557e5b95|

镜像的 tag/文档版本与安装包报告的开发版本分开记录；不把 Qwen4 参考镜像标为黄区的 0.32 实际组合。两镜像内 torch 为 2.10.0+cpu、torch-npu 为 2.10.0.post7、transformers 为 5.19.0。所有 Python 源码分别保存 3512 和 4656 个文件的 SHA；AST 解析错误均为 0。

回执：`p1-032-no-device-receipt.json`、`p1-qwen4-no-device-receipt.json`。每个候选目录 12 份原件逐文件核对 SHA。完整框架清单为 `p1-installed-framework-manifests.json`；完整源归档在 `.codex-tmp/p1032/ca63/framework-python.tar.gz` 和 `.codex-tmp/p1q4/p1-qwen4-check/ca63/framework-python.tar.gz`，远端对应本项目 p1-032-check / p1-qwen4-check 原目录保留。

## 0.32：已定位的真实路径

|范围|安装源码事实|对本轮的影响|
|---|---|---|
|宿主入口|CLI 为 launchers.cli_args；实际 build_app 的调用者是 launchers.api_server.entry，其函数来自 launchers.app|kit-a5 导入和真实调用者 globals 核对通过；不能只 patch 旧 re-export 模块|
|V1 runner|worker/v1/model_runner.py，execute_model:2347、sample_tokens:2882；旧 worker/model_runner_v1.py 路径不存在|旧路径探测失败不能解释为没有 V1；必须以实际 runner 类与源码核对|
|V2 runner|worker/v2/model_runner.py，execute_model:706、sample_tokens:408；worker.py:596 依据 self.use_v2_model_runner 选择，该字段来自 vllm_config|不是仅重命名类；V2 不随 V1 一并开放|
|请求行|V2 使用 req_states、input_buffers、batch_req_state.req_ids/idx_mapping_np 与 execute_model_state.input_batch；还处理 draft token 和 valid-token 计数|kit-a5 的 runner.input_batch.req_ids/_req_ids 与 req_id_to_index 逆映射不足以覆盖 V2；导入成功不构成采集证明|
|W8A8|AscendW8A8DynamicLinearMethod.apply 支持 Tensor / PreparedLinearInput，并涉及 act_quant_type、scale 压维及输出扩维|quant.dynamic 被现有语义守卫拒绝；需要审查 INT8 实际分支，不能只追加类名或源码 SHA|
|V1 采样|sample/sampler.py:18 的 random_sample 在 global_stream 中产生 exponential_，随后 wait_stream、record_stream，再 probs.div_(q).argmax|现有 sampling.exponential 守卫拒绝；新增流顺序与消费关联要审查|
|V2 采样|worker/v2/sample/gumbel.py 的 Triton kernel 产生 Gumbel noise 并加到 logits|不能把它当作 V1 exponential 张量除法的同一个 C22 消费路径|
|KV 释放|engine/core.py:657 仍有 schedule→execute/sample→update；scheduler.py:2766 在直接 free 之外还有 pop_blocks_for_free/deferred_frees，KVCacheManager.free:620 交给 coordinator|C20 的旧字节门禁拒绝正确；需覆盖异步/延迟释放和恢复先后关系，不能只确认 free 方法仍存在|

本轮源码只审查，不改故障数学，也不把 C20/C22 纳入 E1 R1/R2 的默认开放名单。它们单独列为后续适配范围。

## 守卫结果不能直接换算为失败名字数

0.32 匹配的两项为 gdn.kernel、rope.kernel；结构可接受的两项为 native.norm、quant.prepared。其余 11 项拒绝见原件。Qwen4 参考镜像仅 quant.prepared 结构可接受，sampling.exponential 的旧路径缺失，其余 13 项拒绝。

对 R1/R2 的既有 ca63 初始化轨迹进行逐名关联：R1 的 8 个量化名和 R2 的 weight.scale_corruption，共 9 名实际调用 quant.dynamic 守卫；其余 20 名在该轨迹中没有直接调用这 15 条源码守卫。这不意味着其余 20 名在 0.32 已可开启：所有名字仍需现场底座、真实角色、消费、恢复和部署身份。

只读 C23 survey 会检查 tp.parallel_state；实际 Foundation.prepare 还走独立的现场协议与函数/源码身份检查。因此“tp.parallel_state 拒绝”不能未经调用路径核对就扩写成“65 名全部被同一门禁拒绝”。GDN 的全局检查也应与实际是否遇到不透明消费者区分。单独的 engine.step / engine.free_request / engine.free 字节检查均拒绝，它们属于 KV 释放路径，不等于 C36 控制底座的同一检查。

## Qwen4 参考源码与模型判断

已把之前 COPY 层提取的 920 个 vllm_ascend Python 文件与完整运行镜像导出的文件逐一比较：920 相同、0 改变、0 缺失。回执为 p1-qwen4-layer-to-installed-comparison.json；后续模型判断可引用这些已核对的安装源码，不再只依赖 COPY 层。

参考镜像实际 CLI 定义在 vllm/entrypoints/common/cli_args.py:445，而 kit-a5 寻找 launchers.cli_args，故当前 kit 不可直接用于该参考镜像。尚未改 kit；实际黄区镜像到达后再决定是否需要 kit-a6。

## ca66 前的审批边界

已完成镜像/安装字节、无设备源码门禁、入口与主要协议差异的收集。ca66 不应描述成“只加 0.32 版本号”：E1 至少需要明确宿主 CLI/build_app/ErrorResponse、实际 V1 runner 身份与请求行、W8A8 INT8 分支及必要的 TP/GDN 源码契约范围。每一项须保留现有类型、成员、消费、恢复和负例检查；未审定分支继续拒绝。

当前还没有批准 ca66 产品改动，也没有批准 E1 上卡。待具体源码契约审查范围形成后单独报批；此文件不是授权，也不把无设备结果提升为实机适配或 L3。
