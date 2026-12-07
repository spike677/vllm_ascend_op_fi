# ca33 通信观测复测

ca32 在注入前双 rank 拒绝 COLLECTIVE_CUSTOM_OP_PATH，耗时 703.21 秒。标准状态查询证明无 owner、资源归零、未进入 recovery_required；本窗口已关闭，未开启故障，原件保留。

实际第一条通信位于 vllm::maybe_pad_and_reduce 内。TorchDispatchMode 看不到内层 all_reduce 事件；原件同时记录到 entry→original→communicator→distributed 的真实调用。因此改为额外跟踪已核对源码和函数身份的 parallel_state.all_reduce，强制记录 tensor、group_name、返回值，并加入完整调用链核对。可见的算子事件仍校验，缺少真实注册函数边界仍拒绝。新增嵌套算子 CPU 正例和删除边界负例。

只改观测与审查，不改通信数学、Native 或日常执行。ca33 重新执行无设备检查，再在独立有界窗口重跑 C24 基线、真实故障、消费、标准 clean、16 条答案与完整 logits 的 c22 逐位比较及双 rank 审计。通过之前不增加 41/65 的实机计数。
