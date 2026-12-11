# D 阶段：V2-Lite 实测与绑定修复

## 0.26 首轮
w80 三项 Norm 通过，两个 rank 各 27 个 MLA 层的真实状态池完成原位清零，随后推理恢复逐位一致。w81 已完成的 41 个写入前拒绝保留；第 42 项尚未注入就被工具的普通 attention KV 屏障拒绝。该工具不适用于 MLA，已按模型分开接线，未改变产品准入。
w82 继续剩余项：6 项通过、2 项注入后效果证明不足但恢复成功、15 项写入前拒绝。activation.nan/zero 的多站点同时注入出现幂等改写，不能把无变化站点计为通过。初次与最新结果分别评分。

## 修复候选
源码 5fd39825d12b3bb18057f7df91a40edbb0be520c。增加精确镜像/源码绑定；允许已核对、继承原 all_reduce 的 GroupCoordinatorPatch；LogitsProcessor 在 head dtype 与模型 BF16 相同时的直接路径；TopKTopPSampler 的真实 nn.Module forward_native 绑定。外来包装、不同 dtype、未知源码仍拒绝。Native 和机制数学实现不改，逐文件差异见 v2-bindings-byte-comparison.json。
CPU 共 1147 项，0 失败/错误、4 项因缺服务依赖跳过。两个镜像均通过无设备安装检查，详见同目录 CPU 与安装回执。w84 正在卡 2/5 验证该候选的 24 个受影响公开项；Native 因缺已验证库暂不纳入该窗口。

## 新镜像首窗
w83 三项 Norm 均产生输出变化，标准恢复和全 Worker 审计通过，但 MoE 层后的消费计数未闭合，三项均记 FAILED。原件显示 vllm::moe_forward_shared 被观察到，但未取得数值消费证明；不能仅凭输出变化放行。继续按实际源码和对象核查。

所有窗口原件及 SHA 保留；不登记资格、不打标签、不切 LATEST。预测文件保持 A4 冻结身份。
