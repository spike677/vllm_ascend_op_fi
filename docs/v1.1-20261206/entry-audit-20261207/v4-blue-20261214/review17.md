# 12 月 14 日验证记录

## 黄区取件

|范围|Git 标签|提交|
|---|---|---|
|V4.1 基础|yellow-kit-v41-r2|9e348c38af1e8a95b2254cd9936eb30032c7e37b|
|V4 增量|yellow-kit-v4-r3|112e9e9914fab4797df3809ad63ca6d758762d1e|
|V4.1 增量|yellow-kit-v41-r3|112e9e9914fab4797df3809ad63ca6d758762d1e|

远端已回读。原 V4 r2 标签保留。取件先按 [基础说明](yellow-kit/README.md) 验证，再照 [增量说明](increment/README.md) 运行对应模型的清单。[双卡逐项结果](handoff17.md) 给出写入、消费、恢复。两份增量清单各 15 项，第 3、13、22 行仍是蓝区开发结果。清单的 SHA256SUMS 文件摘要如下。

- yellow-kit 为 `3e7cbae9836af7bd1877fa89e33f40892de9ed991ad2019a69a65a5eff68469d`
- increment 为 `b364bcf175c4c2ea2f69c6065b6a25c605735beac900fc086f3e6886a445b066`

## Qwen4 实权重

[原始计划](dcat-blue-1214-q4-qproduct-r4-input.json) · [绑定](q4-survey-r4-bindings-v4.json) · [独立复核](dcat-blue-1214-q4-qproduct-r4-review.json)

qproduct-r1 的 Worker 1 在启动后预热阶段退出。宿主看到 exit 5 和 recovery_required。r3 在权重载入 14/14 后、第一次控制 RPC 前退出。两个窗口均无可证明根因的 Worker 异常栈。Docker 未标记 OOMKilled，不能由此排除进程级退出。保留首败。r2 已复跑七专项，但第 2 行请求选择了 BF16 o_proj，无法用 INT8 规则处理。两个 rank 均拒绝时，应审查未写入证据，不能要求产生清理回执。

r4 在准入前排除六项类型不符的绑定，保留全部拒绝原因。QKV 的 INT8 候选需要独立的适配和验证。新增进程与内存采样，运行 755.19 秒。审计读取两 rank 的全部目标，query 与 clean 末次计数相同。GDN 两项、QSA 四项、router 一项及 7、38 两项完成。内存 failcnt 为 0，未重现进程退出。未确定历史退出根因。

三次无注入文本均为 ` 4, `，与第一次相比，后两次所选 token 的最大绝对 logprob 差分别为 0.0687、0.0333。第 7 行回答变为 ` 1, `，38 为 ` downhillansa slumpSmooth`。其他七项未观察到文字变化。九次清理后文字均恢复，审计归零。基线本身有波动，保留 exact=false。不能用概率漂移证明效果，未授予正式资格。

## NZ 布局与 TransData

在 V4.1 [第一轮增量实机记录](dcat-blue-1214-v41-increment-r2-review.json) 的独立 INT8 NZ 样例中，直接转 int16 后第一次同步出现 TransData 失败。此进程内后续复制结果不作为位置修改的证据。无填充、逐字节可分的 INT8 变换才允许直接走存储视图。

[0.30 独立样例](dcat-blue-1214-v4-increment-r1-review.json) 和 [0.32rc1 独立样例](dcat-blue-1214-v41-increment-r4-review.json) 用新进程验证行和槽位修改。转换为 ND 后修改逻辑位置，转回 NZ，在原存储写回、读回并核对恢复字节 SHA。0.32rc1 同窗再跑 15 项全部通过。合成样例没有验证真实 KV 生命周期或真实 LM-head NZ 同步，不能据此登记第 40 行。
