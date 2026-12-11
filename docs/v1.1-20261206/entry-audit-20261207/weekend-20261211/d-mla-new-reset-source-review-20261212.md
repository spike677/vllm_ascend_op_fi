# D：新镜像 MLA 恢复接线审查

源码提交 27d9ccd05，四个新镜像源码 SHA 仍取已核对的 mla_component_reader.NEW_IMAGE_SOURCES。不是更换冻结 v3 预测；后续实际差异仍按原预测评分。

缺口：新镜像使用 vllm_ascend.attention.mla_v1.AscendMLAAttention，原 dispatch 只把上游 MLAAttention 送到 MLA 重置器。即便改路由，旧 spec.compress_ratio 字段在新规格中也已改为 tokens_per_state。输入 Norm 的新镜像 MLA 消费者识别已有独立实现。

依据：mla_v1.py 的 AscendMLAAttention._get_ascend_cache_layout 明确导出 latent/RoPE 维数、量化和存储标志；AscendMLABackend.get_kv_cache_shape 返回四维块/位置/头/特征布局。core/kv_cache_interface.py 的 AscendMLAAttentionSpec 声明主缓存、稀疏格式与页布局；vllm/v1/kv_cache_interface.py 的 MLAAttentionSpec/AttentionSpec 明确 tokens_per_state、num_heads 与 cache_role。

改动仅限恢复适配：新类显式选择 profile=030；使用既有两阶段 prepare/commit。新分支要求普通 dense、CP1、非投机、tokens_per_state=1、单物理头、无 sparse/packed/HIF8/量化/host/offload/特殊 block stride；spec 的 latent 与 RoPE 维数必须与 owner 相同。原 026 字段和分派保持原行为。所有 view 必须由框架池拥有，禁止参数别名；提交前核对全部 Worker boot/prepare token；只清零当前请求状态，不写旧快照。

28 项针对性 CPU 通过，包括新旧 MLA、QSA、普通状态恢复；新分支的布局、规格、源码和 owner 负例均证明未写入。完整 CPU 1143 项通过（4 项依赖交镜像），双镜像各17项基础及335项核心无设备检查通过、无跳过；新增四项恢复测试也在两个镜像中执行。后续 V2-Lite 实机尚待完成，不登记资格。
