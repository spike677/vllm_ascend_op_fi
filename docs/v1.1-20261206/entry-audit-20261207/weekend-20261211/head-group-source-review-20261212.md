# 新镜像标准 TP head 组修正

w85 的 LM-head/logits 项在写入前被 M2_HEAD_COMPOSED_HEAD_UNREVIEWED 拒绝。实际安装 vllm_ascend/ops/vocab_parallel_embedding.py 的 SHA 为 b265351f5c8ddaaf6c036565f61bb6b8d2f66d3c91926ea19e68f9eccf1979d6，与已抽取的静态源码一致。

该源码第 186–193 行构造 STANDARD 计划时设置 output_reduce_group=实际 TP 组。该字段服务于 embedding 的归约，不能据此把普通 LM-head 判成组合并行；logits 的 gather_lm_head_outputs 在 STANDARD 分支使用实际 TP gather。

修复只允许 output_reduce_group 为空或就是当前 tp_group 对象，保留 STANDARD、实际 shard rank/size、token_exchange_group 与 output_gather_group 为空、源码身份和 ModelState 守卫。同样成员数的新对象仍拒绝。未允许 fine-grained、PCP 或外部分组。

源码提交 4cefd1b9。20 项针对性 CPU 测试通过；完整 CPU 1152 项，0 失败/错误，4 项服务依赖跳过；双镜像无设备安装通过。与上一 MoE 候选仅 head_protocol 和测试两文件变化，见字节对比。实际开启、效果和恢复仍待专窗复测，未登记资格。
