# Qwen 本地列投影与 Native 输入交换

产品提交：46dc82dfd。两镜像各复核 row20、row39；未生成 NPU 新资格。

- 实际选点为 dense gate_up、全注意力 qkv、非交错 GDN qkvz/ba。LoRA、PCP、SP 和自定义/分块线性路径不能沿用。目标集合、真实 TP、方案实例、INT8 权重与 BF16 scale 分别校验。
- row39 仍是末个有效行只累加 K/64 的现象代理，未改数学实现，不表示真实硬件累加器损坏。
- row20 用同层 Norm 的 residual 临时替换真实 DQ 输入。DQ 是原字节的实际读取者，QMM 消费由该 DQ 生成的独立 INT8/scale 对。既不重放算子，也不声称 residual 天然连接到 DQ。
- NativeRegions.consumed 记录当前流事件并同步；Native restore/read/write 校验与同步完成后，Python DQ 包装才返回。新镜像 GDN 的 ba 流与主流仍按框架事件衔接，后一个 Python 投影调用不会早于前一个输入恢复。
- 旧镜像 qkvz 的 z 切片还进入 gated Norm；新镜像 packed core 同时消费 qkvz/ba，两个消费者分支分别列入图。恢复后还需排空并清理下游 KV/GDN 请求状态，失败仍隔离。

完整 CPU：1082 项，0 失败/错误，4 个服务依赖检查跳过。独立 HEAD 导出仅覆盖本轮五个文件。v3-qwen-local-registry-impact.json 证明仅四个模型/角色值变化，并记录 Native 恢复实现的原件 SHA。

回溯共 110 条：101 条具有正向 v3 源码连接，7 条具有负向审查，106 条完成语义核对。Qwen4 共享 DQ 尚需复核；三条原件不完整继续保留，不能包装为通过。回溯不计预测准确率。
