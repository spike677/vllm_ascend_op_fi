> 已被完整任务 912ef2df（2026-12-02）取代：2a1fc365 仅为开发候选；A 守卫失败隔离移入 v1，C 正常结束漂移改为只作废最近通过检查点之后的项。本文保留前一阶段决策和检查证据，不作为当前执行口径。

# 逐项收尾、交付边界与新增组合草案

状态：按负责人 2026-12-02 最新任务执行。原 ccd0390b 冻结保留为历史；门禁修改后需要新身份下完成全部最终回归。

## 逐项收尾

每项仍执行三个完整循环（owner A、owner B、同一 owner B 重开）。工具在已完成的原件上生成 `dcat.item.closing.v1`：绑定服务基线 SHA、实现/工具身份、同组 Worker、机制、三个循环原件和每 rank 的恢复证据。逐项证明不新增推理、不修改注入、恢复或生命周期。

审查器重新读取并校验原件 SHA；最后 OFF/health 的完整 hidden/logits 必须与服务原始基线逐位一致，两个 rank 的消费者、字节恢复、资源归零和金丝雀均须成立。证书只能用于其原件内的实际循环，不能借给其他 owner 或记录。原有三个循环的效果与一致性门禁继续执行。

之后某项中途使引擎退出时，该项没有完整证明，失败；前面已完成项保留。服务正常结束时仍采收尾基线；发现漂移则将本服务所有项的最新结果指向全服务失败证明，一页总结一并失效。历史逐项证书仅作审计记录，不能绕过更新后的全服务结论。未取得正常结束记录时保存 `service-closing-incomplete.json`，不伪造正常收尾。

单循环开发演练不生成三循环逐项合格证明，也不计入最终或跨进程资格。旧启动窗口在加载模型前因主机校验导入产品模块失败；工具改为延迟加载产品解析器，明确选择参数的校验无需安装产品或 torch。

## 本次唯一登记组合

P5 只覆盖 Ascend910B4 / CANN 9.1.0 / 固定 vLLM 0.26 镜像 `sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702` / Qwen3.8-27B W8A8 / TP2 / eager，以及分别核验的 profile range 和模型制品 SHA。不能推广为所有 A2 或 A3 已合格。其他身份必须拒绝并另行登记。

已知限制：本轮不改守卫失败时引擎退出策略。v1.1 必须在进入黄区其他 A2 型号前，完成修改前拒绝、修改后可安全恢复和恢复安全性未知三类失败的隔离及实测。当前完成的代码移植不等于黄区 Controller/bootstrap 和用户入口已验收。

## 黄区最小接入链路

1. 校验最终 wheel、实现清单及 Native ELF/sidecar SHA，装入与该组合完全相符的专用部署；不得从 experiments 导入执行 provider。
2. 在 Worker 模型就绪、对外接受请求前，部署自身可信初始化先安装 authority；该对象必须与 `authority_for(worker)` 相同，operator 必须经部署鉴权。公开 RPC、用户 FaultConfig 和本工具均不得新建或替换 authority。
3. 从安装包 `demoncat.runtime.vllm_ascend.worker_extension.qwen38.extension` 导入并调用 `configure_qwen38_bootstrap(worker, authority=authority, operator=operator, options=options, persistent_operator=persistent_operator)`。options 精确字段为 mechanisms、censuses、canary_tokens、native_library、native_sha256。census 必须逐 rank 来自当前部署；canary_tokens 为实际处理的 token。此入口是串行 TP2 profile；B8 继续使用它已经验收的独立部署接线，不把 max_num_seqs=8 填进串行 bootstrap。
4. Native 库按登记中的绝对路径部署，核对三份 ELF 及构建收据；postwrite 同时带 `dcat-native-build.json`。不重建已冻结 A2 库；换 CANN 或新构建按新组合处理。
5. 黄区 Controller 通过可信 Worker RPC 执行 capability/list/show，然后按登记命名变体 enable，发真实推理请求，读取 status，disable、detach，核对两个 rank 的资源为零及新请求恢复。公共、外部、持久和 B8 的链路分别覆盖。未登记组合与身份漂移应结构化拒绝，不能借验收许可声明正式免许可合格。
6. 黄区真实入口的接线与回执单独归档；蓝区验证不替代此项。

## 新增组合的缩减验收草案（待决定，不实施）

入口检查全部 49 项且不注入 → 每项一个循环 → 每个“故障类＋实际 deployment SHA”代表项三个循环和跨进程 → 原件审查后生成该精确组合自己的 L3。类别相同但 profile/deployment 不同仍分别取代表；实际数量由清单汇总，不能固定为 16。

时间仅为排期估算，不是实测或放宽门禁：入口约 30 分钟；49 项单循环约 50–100 分钟；代表项追加两循环与跨进程约每组 4–8 分钟；profile 切换/模型加载另预留 20–40 分钟。若实际有 20 个代表组合，总计约 3–5.5 小时双卡占用，即 6–11 NPU 卡时；失败定位、重编译和排队另算。取得本轮全部 profile 实测后再修正估算。

需黄区提供：每种 A2 型号和每卡显存、实际 CANN、vLLM/vllm-ascend 镜像或源码 SHA、模型与量化制品 SHA、TP、各 profile 部署参数。负责人批准前，当前最终 49 项三循环及跨进程要求保持不变。

## 本次冻结检查

源码 d695497c；实现 SHA256 `2a1fc365d3f1e2815e15b01c5d131ed2f893b8a4456ae384df245346833709dc`。完整 CPU：564 项，562 通过、2 按原理由跳过。无设备安装检查核对 470 个安装文件；14 个持久变体实现从 wheel 安装目录解析。673 个产品文件中 671 个字节不变；仅本任务两个审查模块变化，三个 Native 库不变。三 wheel 和 SHA 见 `experiments/q38_a2_full_20261201/item-closing-freeze-20261202.json`。这只是最终回归的固定身份，尚不授予任何新组合资格。
