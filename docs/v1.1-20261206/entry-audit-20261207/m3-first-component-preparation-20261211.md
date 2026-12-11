# M3 首批准备（M2 完成后执行）

本页仅复用 M1 的已审源码，未开始 Qwen4 专用实现或实机验收。

实际模型目录：`/home/dcat-q38-full-20261201/qwen4-s0-20261208/model`，只读。2026-12-11 读取的 config SHA：`14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba`；架构 `Qwen4MoeForConditionalGeneration`，40 层、hidden 2048、256 专家、16 个注意力头、2 个 KV 头。配置中的空 quantization_config 不用于推断实际量化方法，加载后的 quant_method/参数表示仍须核对。

第一批先核对实际 QSA 分支：`vllm_ascend/models/qwen4_exp/qsa.py` SHA `41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f`。`fuse_indexer_projection=True` 会用融合投影，不能记作一次 DQ、两次独立 QMM。分开投影分支在 1711 行生成 PreparedLinearInput，主投影和 indexer 分别消费；部分分支在 indexer 前按有效行取 prefix。`use_qsa_hotpath()` 由硬件 capability 决定，不能伪造该判断来进入目标分支。

复用已有 `PreparedInputLedger` 的 owner、代际、frame、请求、存储身份和预算守卫。其现有 consume-once 契约不能直接用作共享包的一对二证明；需要组件级逐调用记录，并逐个关联 main/indexer 的实际 QMM。prefix 视图必须记录确切切片关系，不能仅用总计数或相同 data_ptr 归属。

共享故障只在生产点生成一次错误包；单消费者变体生成私有副本，并证明另一消费者使用原包。既有量化数学继续复用，不能对 PreparedLinearInput 再做一次 DQ。

恢复必须覆盖 QSA 主 KV、indexer 原始/压缩缓存和 GDN 状态。当前重置适配器对 QSA 的不支持保持显式；首批若不能给出完整原位恢复证明，走已确定的实例重建流程并单独记录，不能把 FullAttention/Mamba 的清零证明套用到 QSA。

M2 通过后先完成实际模型的只读绑定和分支记录，再按共享 DQ → Prepared 输入 → 私有副本 → W8A8 → W4 的顺序开展。未知表示拒绝，不将静态预测登记为运行时支持。
