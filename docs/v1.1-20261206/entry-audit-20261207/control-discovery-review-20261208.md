# ca63 control 契约发现与证据审查
仅文档标注；不修改候选、fixed_layer 或执行层，不新增自动降级。
## 结论
C17/C20/C23/C36/C37/C38 均为观测或底座，并非故障数学的目标。底座正式绑定根据现场协议、组与身份取证；不能把只读 survey 中的源码拒绝直接推成所有名字不可用。C20 的旧 Engine 固定 SHA 是另外一条具体检查，仍须如实报告。

## C17
- 故障对象：非故障对象，观测：请求到 slot/page 的归属。
- 发现入口：runner.input_batch.block_table；SchedulerOutput.num_scheduled_tokens；KVCacheManager.get_blocks。
- 算子层已取得：真实 KV 写入/读取处的 slot_mapping、block_tables、sequence_lengths 和张量布局。
- 仍需引擎：request_id 与有效 token 行顺序；请求代际及页面所有权；释放与复用时机。
- 备选：仅提案：关闭 prefix cache、无共享页/迁移/抢占、PCP/DCP=1 时，可研究请求行与实际 block_table 联合推出归属；必须同现有 Engine ticket 交叉核对对象、时机、消费者和恢复边界，不作为回退。
- 源码：`fault_injection/b3/kv_backend_observer.py`, `fault_injection/b3/kv_backend_contracts.py`, `src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py`；SHA 见目录对应 evidence_sources。

## C20
- 故障对象：非故障对象，底座：页面释放前的恢复屏障。
- 发现入口：EngineCore.step；Scheduler._free_request_blocks；KVCacheManager.free；KVCacheManager.pop_blocks_for_free（当前适配器要求存在）。
- 算子层已取得：真实读取结束和设备同步可证明数据不再被读，不能证明页面何时归还分配器。
- 仍需引擎：请求结束和页面即将释放；真实 allocator 返回及下一代复用。
- 备选：无已审算子层替代。不能以最后一个 attention 算子返回代替 free 边界。
- 源码：`src/demoncat/runtime/vllm_ascend/worker_extension/persistent_kv_release.py`, `src/demoncat/runtime/vllm_ascend/worker_extension/v11_kv_release.py`, `fault_injection/b3/kv_release_contract_protocol.py`, `fault_injection/b3/kv_release_contract_monitor.py`；SHA 见目录对应 evidence_sources。

## C23
- 故障对象：非故障对象，底座/观测：实际 TP 组与全 rank 控制一致性。
- 发现入口：vllm.distributed.parallel_state.get_tp_group；GroupCoordinator.ranks/rank_in_group/cpu_group；torch.distributed.get_world_size/get_rank/all_gather_object。
- 算子层已取得：torch.distributed 对实际 ProcessGroup 的大小、rank 进行独立交叉核对。
- 仍需引擎：TP、EP、PCP、DCP 的语义角色；Worker 全局 rank 到 TP local rank 的对应。
- 备选：现有双来源核对已经成立；单独从 collective 张量大小推断组成员不可接受。只读 survey 的源码结果和正式 foundation 的运行时协议分别报告。
- 源码：`fault_injection/b3/capability_inventory.py`, `fault_injection/b3/group.py`, `fault_injection/b3/foundation_binding.py`, `fault_injection/b3/deployment_bindings.py`；SHA 见目录对应 evidence_sources。

## C36
- 故障对象：非故障对象，底座：执行帧、请求行及采样边界。
- 发现入口：runner.execute_model；runner.sample_tokens；model.compute_logits；SchedulerOutput.num_scheduled_tokens；runner.input_batch。
- 算子层已取得：实际 logits 张量形状、数值消费关系。
- 仍需引擎：一步的开始和结束；请求 ID/行映射；execute_model 与 sample_tokens 的跨边界关联。
- 备选：暂无等价算子层替代；仅看到 aten::mm 等数值调用不能重建请求 ID 或帧生命周期。
- 源码：`fault_injection/b3/runtime.py`, `fault_injection/b3/frame_evidence.py`, `fault_injection/b3/foundation_protocol.py`, `fault_injection/b3/contract_observer.py`；SHA 见目录对应 evidence_sources。

## C37
- 故障对象：非故障对象，底座：入口互斥、绑定所有权及失效检查。
- 发现入口：worker.model_runner / runner.model 身份；所包装函数的类声明和实例绑定。
- 算子层已取得：无需从算子层获取此控制协议。
- 仍需引擎：当前 runner/model 实例身份；操作排空与本宿主 pause/resume 的证明。
- 备选：不是需要搬层的数值故障；自身 hook、owner、generation、boot_id、安装字节检查继续保留。
- 源码：`fault_injection/b3/runtime.py`, `fault_injection/b3/foundation_binding.py`, `dcatpfi_tools/b3_contract_control.py`, `dcatpfi_tools/b3_verified_control.py`；SHA 见目录对应 evidence_sources。

## C38
- 故障对象：非故障对象，底座：标准 clean、设备 fence、资源审计。
- 发现入口：Runtime.clean；Runtime.fence；Runtime.audit；torch.npu.synchronize。
- 算子层已取得：设备同步及实际字节恢复证明。
- 仍需引擎：固定控制边界及排空；持久 KV 的页释放另由 C20 提供。
- 备选：不涉及换成算子层；没有恢复证明时不得用控制命令返回成功替代。
- 源码：`fault_injection/b3/runtime.py`, `fault_injection/b3/storage.py`, `fault_injection/b3/foundation_binding.py`, `fault_injection/b3/foundation_protocol.py`；SHA 见目录对应 evidence_sources。

## 审批与验证边界
C17 备选仅为研究提案，本轮不实现；若要替换，须先证明同对象、同时机、同消费者、同恢复方式，再由负责人审批。0.30 无设备检查只确认源码与接口；运行时绑定、恢复及跨环境复用率必须由真实窗口证明。当前跨环境实测通过名字为 0，不能用 A2 0.26 的 29/61 回归替代。
