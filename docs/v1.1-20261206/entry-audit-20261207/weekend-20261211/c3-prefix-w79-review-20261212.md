# C3：w79 新镜像原件审查

Qwen3.8 同一制品，候选62984cf46，621.662秒，初次窗口，无重试。Norm 输出增益256位置、权重重量化32位置均通过独立消费/效果/恢复审查。logits.random 两个 Worker 在改写前拒绝 M2_HEAD_DIRECT_PROJECTION_REQUIRED，不算通过。

实际业务缓存命中0→5376；完成 clean 后同提示命中0。全部 Worker 审计归零，teardown 无失败，服务和窗口隔离关闭。独立审查及完整原件 SHA 已留存。

启动后的共享内存广播等待来自首次 Triton 编译：非阻塞 py-spy 栈先后定位 compute_slot_mappings 和 post_update 采样内核，均属未注入阶段，随后自行继续；没有改超时、没有重试、没有改框架。额外诊断原件保存在 w79/diagnostic，并有独立 SHA256SUMS。

C3 验证边界：两个镜像的 Norm，以及新镜像的权重；026 权重、两镜像 logits 维持组件协议拒绝。prefix 开启下 KV 注入仍未开放。本次结果不扩大到所有公共名。
