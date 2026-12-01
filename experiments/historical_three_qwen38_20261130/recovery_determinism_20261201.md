# 恢复不一致：2026-12-01调查记录

状态：**未定性；实机无注入对照被设备初始化阻塞。后续故障对比未启动。**

## 已有原件给出的事实

1. c2 baseline 与 recovery 的目标输入不相同，且不只是数值不同。baseline 选中调用的 computed 为 `[37,34,37,33,53,53,77,67]`；recovery 为 `[38,35,38,34,54,54,77,67]`。两rank相同。也就是说，前六个请求的生成位置晚一步，后两个没有变化。把这两次“首次B8纯decode”直接按调用序号比较，会比较不同语义位置。两rank从logits索引1开始、共79步不等。此证据证明上下文未对齐，**不能据此证明GDN原子累加不确定或恢复代码破坏状态**；对齐后是否还存在误差待实测。
2. c1的5类统计差异需要按参数角色解释。`fused_gdn_gating_kernel` 的参数0/1分别是 `g`、`beta_output`，由 `torch.empty` 分配，kernel写入它们；调用前的NaN是未初始化输出缓冲统计，不是计算输入。源码SHA与完整函数摘录在 `evidence/g0-gating-source.json`。不得通过给输出补零来“修复”比较。
3. c1其余差异涉及完整conv/ssm/cache存储。KV写入的slot_mapping在两次运行中的最大/最小值由44581/1613变为44578/1589；物理槽位确实变化。完整缓存含非当前请求区域，不能直接要求其所有输入统计恢复。需要按该步的请求→有效槽位映射比较，不能用整个cache的均值证明kernel非确定性。c1模型完整hidden/logits仍精确恢复。
4. a3冷启动无注入的request0出现`!!!!!!!!`和非有限logits。它保持为独立环境问题，不能计入任何注入效果。现有记录不足以证明其kernel底层原因。

## g1无注入诊断与阻塞

新增诊断模式不调用Native arm：记录逐步请求prompt哈希、实际computed/counts、layer30–32输出哈希与状态元数据；计划四轮无观察器、四轮msprobe统计观察，后者只采首个B8纯decode。所有轮次保存完整回答、top-5 logprob和各rank完整hidden/logits哈希。

g1容器窗口为北京时间11:13:52–11:14:30。启动报 `DrvMngGetConsoleLogLevel failed (ret=4)`、`Can't get ascend_hal device count`，尚未进入模型推理，推理用时0秒。主动只停止本任务容器后退出137，不能记为OOM或推理缺陷。卡2当时存在外部单卡容器；11:15:59复查卡2/5均有`pt-930-pointwise-precisioncompare`实例，另有旧的跨卡`gyl_test`。容器映射与时间见 `evidence/g1-final-device-check.json`。只凭挂载不声称每个外部容器都有计算进程；实际初始化失败尚需设备释放后的对照确认。本轮未停止任何外部容器，没有隔离监控，本任务已完全释放卡位。

- g1源码清单SHA：`f91f4d6094a8d2a0a32d02a9814ea8992633a47d8cd022ed0b8280df698f2f5d`
- g1日志SHA：`63ec18e7f33c3c349099b304128624762fc7fbdc0cd73ae61db90570811e93ed`
- g1退出记录SHA：`2bae3229de06f9f77743bbfe9284930f5d00e396d645a03a40279c4abc1dbfb4`

## 下次实机判定

先以同一参数重跑无注入四轮，按请求与token位置检查调度是否相同，然后比较完整hidden/logits。若调度不同，使用镜像已有的 `VLLM_ENABLE_V1_MULTIPROCESSING=0` 做单变量对照：它令EngineCore使用InprocClient、取消后台busy loop，但TP2 Worker仍使用mp executor。源码已核对，**尚未实测，不能称为已解决条件**。启动器`--inprocess`为该对照提供开关。

只有无注入重复与观察器开关比较全部通过，才把条件纳入后续故障门禁。若固定调度后仍有差异，再按首次分叉层比较有效状态槽和算子输出；不推测根因，不修改第三方kernel，不补零掩盖。`diagnostic_review.py`要求四轮、两rank、有限性、完整哈希与调度一致；缺字段直接不通过。

## fault33只读源码发现（不是故障对比）

实际Attention后端只登记kernel block size `[128]`。执行镜像源码中原始`select_common_block_size`函数：管理块128、256、512、1536、3072均选128；64被拒绝。混合模型runner会据此拆分缓存并传入FIA，因此当前公开配置尚未找到两个不同FIA block_size的合法方案。结果为 `fault33_blocksize_census_20261201.json`，不声称底层CANN只支持128，也不把管理块变化当作tiling已变化。尚未做A/B实机，更未达到配置级根因复现。
