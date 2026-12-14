# 首批增量验证交接

V4 与 V4.1 分别在 A2 TP2/EP2 四层小样上完成 15 个单位置试验。同一个实例依次运行每份清单的所有用例。原始权重为 dummy，效果只记录首 token。A3 八卡、真实模型、官方镜像的现场启动及效果仍待确认。开发覆盖另外三行是 3、13、22，未纳入首批清单。

[基础包](yellow-kit/README.md) · [增量操作](increment/README.md) · [V4.1 基础复核](v41-base-review.json)

|模型|库行|实际位置|写入 / 读取（rank 0、1）|基线 → 故障 → 恢复|
|---|---:|---|---|---|
|v4|2|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|7|model.layers.0.mlp|1/1、1/1|14316 → 14316 → 14316|
|v4|9|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|10|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|11|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|12|lm_head|1/1、0/0|14316 → 14316 → 14316|
|v4|18|model.layers.0.input_layernorm|1/1、1/1|14316 → 14316 → 14316|
|v4|19|lm_head|1/1、1/1|14316 → 564 → 14316|
|v4|21|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|23|model.layers.3.mlp.shared_experts.down_proj|1/1、1/1|14316 → 0 → 14316|
|v4|24|@random_sample|1/1、1/1|119799 → 99246 → 119799|
|v4|30|model.layers.0.input_layernorm|1/1、1/1|14316 → 14316 → 14316|
|v4|31|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|37|model.layers.0.self_attn.wo_b|1/1、1/1|14316 → 14316 → 14316|
|v4|38|@tp.all_reduce|8/8、8/8|14316 → 14316 → 14316|
|v41|2|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|7|language_model.model.layers.0.mlp|1/1、1/1|41018 → 41018 → 41018|
|v41|9|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|10|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|11|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|12|language_model.lm_head|1/1、0/0|41018 → 41018 → 41018|
|v41|18|language_model.model.layers.0.input_layernorm|1/1、1/1|41018 → 41018 → 41018|
|v41|19|language_model.lm_head|1/1、1/1|41018 → 70 → 41018|
|v41|21|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|23|language_model.model.layers.3.mlp.shared_experts.down_proj|1/1、1/1|41018 → 0 → 41018|
|v41|24|@random_sample|1/1、1/1|119799 → 99246 → 119799|
|v41|30|language_model.model.layers.0.input_layernorm|1/1、1/1|41018 → 41018 → 41018|
|v41|31|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|37|language_model.model.layers.1.self_attn.indexer.wq_b|1/1、1/1|41018 → 41018 → 41018|
|v41|38|@tp.all_reduce|8/8、8/8|41018 → 41018 → 41018|

表中位置是本次解析结果，现场不沿用层号。第 12 行的 token 10–12 在 rank 0 的词表分片中，rank 1 必须零写入、零读取。第 38 行使用 TP 入口。第 10 行是尺度偏大变体。第 2、21 行的 V4.1 变体使用索引投影。

- [v4 双卡回执](dcat-blue-1214-v4-increment-r2-review.json)　203.28 秒，原件清单 SHA256 `f662e1e35c95a725c741103a03a151c11a9507c6b91e798b707ac77fa1048836`
- [v41 双卡回执](dcat-blue-1214-v41-increment-r2-review.json)　195.93 秒，原件清单 SHA256 `ea1c25d18a1111f0d6d2b781e17572db9f53c8e3c40f227734b953992fdd81a7`
