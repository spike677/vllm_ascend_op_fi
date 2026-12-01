# alias ND 视图写入丢失（2026-12-01）

结论：`LOGITS_CHANGE_ONLY`，已完成 msprobe 统计采集。组合为 124 A2 / Qwen3.8 W8A8 / vLLM-Ascend 0.26 / CANN 9.1 / TP2。

这是 **ND 语义变体（视图写入丢失），不是历史 NZ 机制的原样复现**。不构造 as_strided/NZ 触发条件，不清零原 base，不人为追加 copy_ 拼写入链。

## 自然链和范围

g5 普查确认 16 个 full-attention 层，两 rank、两轮稳定出现。选择 `language_model.model.layers.31.self_attn.attn`：Attention.forward 自然分配 output base，impl 实际写入同存储视图，gate 的乘法读取原 base，o_proj 消费 gate 输出。完整存储、偏移、字节哈希与设备消费完成证据见 [普查](alias_census_qwen38_20261201.json)。仅此完整链用于放行；普通 aten view/slice 的存储关系不当作设备消费者证明。

故障阶段每次调用 `actions.independent_storage` 克隆视图，确认字节相同、存储不重叠，再把真实 impl 的 output 参数改向副本。真实写入仍由原 impl 完成。原 base 保持写入前字节，gate 和 o_proj 真实读取它；设备消费者完成后释放临时副本。没有污染持久 KV 或 GDN 状态；前缀缓存关闭。

## 六阶段与效果

g22 的 baseline / baseline_repeat 均 8/8 正确；两次 fault 均 1/8 正确，7 题出现连续 `!` 并达到 512-token 上限。因截断不算最终回答异常，没有登记为 ANSWER_ANOMALY_PROVEN。完整 hidden/logits、调度、文本在两次故障间精确一致，recovery / health 均精确恢复基线并为 8/8 正确，因此按已授权的 logits 降级口径采集。

- 每 rank 基线/恢复/健康 79 次调用；每个故障阶段 512 次，全部实际命中并有设备消费者证据。
- changed 调用数：两个 rank 均 512；changed_elements 累计分别 12,262,176 和 12,262,175。累计数可重复计入不同步骤的同一位置，不是唯一地址数量。
- 首个对比点 1,986,560 个 logits 中 1,976,596 个变化，最大绝对差 6.4375，平均绝对差 0.567525506。
- 后续 511 步包含非有限 base/logits，来自未被更新的旧存储；不能拿 NaN 的数值差当作有限误差。
- 观察器基线、故障、恢复三轮与非采集参考逐位一致。原方法及观察钩子成功移除；容器 exit 0。
- 推理阶段总墙钟 864.986 秒，包含统计采集与同步证据成本，不是 kernel 用时。

[独立审查](evidence/g22/alias-review.json)逐 rank 核对每一步的调用覆盖、原 base 未被写入、gate 和 projection 消费哈希、设备完成及释放，全部通过。

## 统计包与边界

[统计包](evidence/g22-msprobe.zip)：2,689,256 字节，43 个原件 SHA 校验通过。SHA256：`9996b478f0ade2202128be404c9147fc5becb66a17d9cae571d70af445efed26`。

两个 rank 的统计节点均为 2116 / 2119 / 2116；故障时额外三项是差异计数操作。按固定 attention 调用顺序关联的 layer31 FIA / gate / QMM 统计显示：FIA 计算结果不变，gate 输入变化，QMM 输出变化，选中链的恢复统计一致。详见 [统计对照](evidence/g22-msprobe.chains.json)。该 API 序号关联只是统计展示，真实存储和消费者证明以原件中的 alias events 为准。

全模型统计窗每 rank 仍有 180 个恢复统计节点差异，包含状态/临时缓冲区及观测操作；保留完整列表，不宣称全窗口每个内部张量均恢复。恢复门禁基于原始完整模型输出哈希及选中实际消费链，未放宽。

## 接线失败与修复记录

g21 在无注入预热即报 ALIAS_CONSUMER_STORAGE_INTERVAL_MISMATCH，未执行故障。现有 msprobe 会在编译前后 restore/register API；把 alias 接线延后至无注入预热完成后，g22 保持同一严格链守卫并通过。现有工具源码的只读审查副本见 evidence/msprobe-wrapper-analysis。未修改宿主 msprobe、CANN 或产品机制。

启动器还修复了一次本地占位符碰撞，发生在远端创建之前；没有将它计为 NPU 故障。

## 原件

- [g22 原始回执](evidence/g22/evidence/report.json)：`203184d4faef6277e9eabe4ec12b7ad4b4ee8c1dc95b6ca4130be87029b419f4`
- g22 probe.py：`e4835f3d6a84405456b466bb066fdd911979843ac2c615f7758fea8d6a7483f4`
- g22 alias_census.py：`e5607608dbead44c902eba70e83aa450eaf571334f0416ae8e45c9c6aa9cef64`
- g21 失败原件原样保留；g5 原普查原件原样保留。

卡 2/5 独占监控已于北京时间 2026-12-01 14:05:48 结束，本任务容器全部退出。外部容器和数据保留，未改变调度器配置。
