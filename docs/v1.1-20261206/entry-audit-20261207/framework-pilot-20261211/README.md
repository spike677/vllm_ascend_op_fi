# 三模型开发期对照

本试验使用两个已封存镜像的安装源码，不加载权重、不执行远程模型代码。通用解析器生成注册、调用和候选数据流；Codex 按固定 schema 补充四类关键组件的语义。文件、行号、SHA 和显式调用由程序复核。CPU 32 项通过，16 个生成文件经独立再生成校验一致，详见 `verification.json`。

## 能提取什么

|模型|实际 Architecture|类节点|调用节点|词法数据流|重点语义|
|---|---|---:|---:|---:|---|
|Qwen3.8|Qwen3_5ForConditionalGeneration|144|2670|1465|动态量化、Norm 残差、分页 KV、GDN|
|Qwen4|Qwen4MoeForConditionalGeneration|198|4095|2278|共享 DQ、QSA 缓存、GDN、HC|
|DeepSeek V4.1|DeepseekV41ForCausalLM|141|3028|1371|CSA/source-sharing、压缩 KV、Indexer、MoE 路由|

图包含继承、import/别名、工厂返回、已封存的 patch/setattr、CustomOp 替换候选及条件。词法数据流不是张量生命周期证明。Qwen 两项为回溯核对；DeepSeek V4.1 未提供实际部署 config，当前仅冻结源码条件下的候选预测。

## 语义结论与缺口

- Qwen3.8：DQ/QMM 连接、Norm 的 Tensor/tuple 分支、分页槽位读取和 GDN 独立状态均有既有源码语义依据。图不是原 M1 语义的完全自动重建：6 个重点源码引用中 2 个所在类自动到达，4 个仍是开发者补充审查。
- Qwen4：分开投影时，同一 PreparedLinearInput 可由主投影与 indexer 消费，indexer 还可能只读有效行 prefix。融合投影是另一条路径；INT8 和 MXFP8 不能共用表示假设。现有 consume-once ledger 不足以证明共享一对二，M3 需要生产点单次改写、逐消费者关联。HC 混合不是 RMSNorm 方差故障；GDN 不是分页 KV。
- DeepSeek V4.1：压缩比分支、C2 ring、source-layer prefix 及 Indexer 选择有明确源码。压缩 cache/索引 cache/滑窗 cache 不能按同一 KV 表示处理。内部 router 分支向 experts 传入的是 hidden states，不是浮点 router logits；不能把它当路由分数加噪。外部 gate 与内部 router 分别适配。
- 当前缺口：工厂元组下标、opaque custom-op 内部派发、运行时 patch 激活及真实共享 Tensor join 仍不能全部自动展开。动态条件留在预测中；内核内部操作数缺失单独标记。

## 六级统计口径

|级别|旧镜像 0.26|新镜像|说明|
|---|---:|---:|---|
|已发现|366|445|注册架构名称，含未选择的候选|
|已解析|352|378|唯一、无未决激活条件的实现；不是所有候选解析的并集|
|Ascend 已接入声明|10|41|仅源码注册声明；不冒充此次运行已激活|
|组件已提取|1 个模型图|2 个模型图|本轮选择 Qwen3.8、Qwen4、DeepSeek V4.1；不能把未遍历架构算为零组件|
|故障可映射|待逐契约语义确认|待逐契约语义确认|候选类匹配分别为 64、64、34 条关联，不等于支持数量|
|实机已验证|本 CPU 试验 0|本 CPU 试验 0|M2-G 单独按候选、模型、角色和窗口列证据|

Ascend 没有专属 override 不代表无法运行；平台通用实现还需安装和绑定证据。65 个公开名称映射到 67 条契约关联，`vision.compute_precision` 有多行关系；统计保留名称与关联两个分母。源码引用检查通过 38 项，不代表 38 项故障通过。

## 产物与后续

- `framework_profiles/`：软件栈接口、源码协议和候选组件规则。未纳入本试验的版本分量明确为 null，黄区交付里程碑补齐实际镜像证据。
- `model_profiles/`、`fault_adapter_proposals/`：语义及绑定提案，未作为运行时注册输入。
- `predictions/`：逐行、逐公开名称的候选、条件和缺口。
- `component-graphs.zip`：完整图及注册发现；`manifest.json` 记录所有生成文件 SHA。

v1.3 的三档支持策略不以“未审核”整体拒绝模型；已有适配器的组件可以自动组合，但必须先补齐关键共享/分支语义并通过运行时角色试注入。这里尚未完成该自动放行接线，不能把候选匹配数报告为已开启数。DeepSeek-V2-Lite 将单独冻结实际配置预测后再上卡；本 V4.1 条件预测不替代它。
