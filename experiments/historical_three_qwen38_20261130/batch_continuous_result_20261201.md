# Batch 持续注入结果（2026-12-01）

结论：`ANSWER_ANOMALY_PROVEN`。L3 / P1 原始短题（g20）首次出现可重复的最终回答错误，已停止加量并完成三轮 msprobe 统计采集。

组合：124 A2，Qwen3.8 W8A8，vLLM-Ascend 0.26，CANN 9.1，TP2。历史 Native 描述符后端及控制模块字节不变；没有改用 torch 共享 scale。

## 具体异常

题目：`How many even integers are in [3, 8, 14, 7, 20, 11, 42]? Reply with only the integer.`

固定参考答案为 **4**。baseline / baseline_repeat 为 **4 / 4**；fault / fault_repeat 为 **3 / 3**；recovery / health 为 **4 / 4**；统计采集的 baseline / fault / recovery 仍为 **4 / 3 / 4**。所有回答自然结束，不是截断或格式变化。

每 rank 自动发现 304 个文本动态量化投影，g20 每个故障阶段实际命中 2,736 次。每次均有历史 Native prepare/execute 及真实 QMM 消费证据。完整 observed hidden/logits、调度、文本在各自重复阶段精确一致，OFF/health 精确恢复。

## 逐级记录

|运行|范围/语料/批组成|每 rank 故障调用|首个对比点 logits 最大绝对差|基线→故障正确题数|推理阶段墙钟秒|
|---|---|---:|---:|---:|---:|
|g8|L1/short/P1|4|1.75|7→7|71.143|
|g10|L1/long/P1|78|1.59375|8→8|239.710|
|g11|L1/extended/P1|395|1.6875|4→4|1035.392|
|g14|L1/long/P2|78|2.125|8→8|352.841|
|g15|L2/short/P1|256|2.15625|7→7|76.676|
|g16|L2/long/P1|4992|1.6875|8→8|299.168|
|g17|L2/extended128/P1|15680|1.53515625|8→8|817.956|
|g18|L2/long/P2|5056|6.953125|8→8|446.190|
|g19|L3/long/P2|24320|7.44677734375|8→8|768.368|
|g20|L3/short/P1|2736|7.859375|7→6|205.099|

g20 基线与故障的归一化调度轨迹相同：`True`。L3 的 P2（g19）先完成，8/8 正确；随后 P1 短题出现异常，按首次命中停止规则，不再运行 L3 其余长题。`extended128compact` 已预先准备，但没有运行，不作为证据。

L1 的 extended 每题 242–396 token；L2 的 extended128 每题 190–246 token，均自然结束。g11 有一题基线已遗漏，故障进一步遗漏，未用它放行采集。g13 跳过混合调用，仅保留为旧范围对照；完整 P2 以 g14 为准。P2 的长请求按真实调度错峰入队，保存内部/外部请求 ID 映射；离群 prompt 在不注入时按实际 per-token scale 分布选定。

同一请求在 P1/P2 的已比对答案仍正确，仅观察到格式差异，尚未证明最终回答质量依赖批组成；该限制与 L3 已确认的回答错误分别记录。

## msprobe

[统计包](evidence/g20-msprobe.zip)：11,188,515 字节，SHA256 `d5485fdf7bee316df9ee54ff4ce61a01e939d4940c70720e314c708f9f72d5a1`，67 个原件完成 SHA 校验。只采统计量。

每 rank 捕获 layer0–1 的 10 条 DynamicQuant→QMM 链。首链输入统计不变，基线 scale 范围为 0.0263287406–0.3956692815；故障 scale 的 min=max=0.3956692815，Q 和 scale 的统计与 QMM 实际输入相符；QMM 输出变化，10 条链的恢复统计全部一致。详见 [量化链审查](evidence/g20-msprobe.chains.json)。

[整窗审查](evidence/g20-msprobe.review.json)仍保留不通过：节点数 391/321/391，正常阶段额外 scale 分布计算带来节点差异；每 rank 另有 16 个 GDN/临时状态相关恢复统计差异。没有将其改为整窗恢复通过。模型输出完整哈希恢复与量化链统计恢复由各自证据证明，不能据此声称所有内部状态逐位不变。

## 证据范围

完整 hidden 指每次 compute_logits 输入张量的全部元素，完整 logits 指其输出张量全部元素；不是全模型每层所有激活的转储。数值差异指标来自首个记录点；全部记录点保留 SHA 与有限性。推理墙钟包含证据同步开销，不等于 NPU kernel 时间。

[逐调用审查](evidence/continuous-audit.json)核对每个站点和真实调度行，不只比较总计数。

## 原件 SHA

- [g8 原件](evidence/g8/evidence/report.json)：`da753a92ef2cb1e98afdd7fb56cf051b316d8f7e905879ba84af5cb387a7c150`
- [g10 原件](evidence/g10/evidence/report.json)：`197b04eae617740b3940c027323411eb6d32f5b4ddf80c88ef1c2978009b7141`
- [g11 原件](evidence/g11/evidence/report.json)：`93352ebb843202b470f1b497de44b44786525115b7288681ac921320cb74ecc5`
- [g14 原件](evidence/g14/evidence/report.json)：`0fd7c7cd8771602eef663c1767a7fc3cb9e363f1b69e8843263918f682cddc4c`
- [g15 原件](evidence/g15/evidence/report.json)：`a089df575d048023d9c49326ef786a4d9aebe57f297dbc34509100aecb046733`
- [g16 原件](evidence/g16/evidence/report.json)：`a6083795e4c6d24cf1e00d5775772f5bcfdc68b005e80bd9488b5e6c509d98be`
- [g17 原件](evidence/g17/evidence/report.json)：`8e3c2b1d79a3b9cdd868e8dd5a07c7ab6e5d517922c7bcd539ec7b7f28ce9f46`
- [g18 原件](evidence/g18/evidence/report.json)：`39fced847a9a61ed9f4236c180e8dab86d74675b6aa375b1a49841d8885711d2`
- [g19 原件](evidence/g19/evidence/report.json)：`1a9b817877a8e76c4eca55079e58c928bb568fda4c04ac001b71ff18e1563326`
- [g20 原件](evidence/g20/evidence/report.json)：`b22b5f6325938feeae3c4bf00a297c2cb731a9cd3d738c995268bac7c819243d`
