# 首批量化投影复核 · 2026-12-15

**适用范围**　[逐个变体的裁定、反证和复测单](projection-review.tsv)共 17 条。原文取自[故障库契约](../../fault-contracts-41.json)的 reference_excerpt 和[来源索引](../../fault-contracts-41.source.json)。原始材料是 Qwen3.8 A3 TP2 的片段，未提供完整触发形状、根因和修复。这里的“一致”只指列出的计算分支。没有一项据此认定历史软件缺陷完整复现或取得正式资格。

|库行与验证分支|Qwen4 A2 真实权重|V4.1 A2 量化小样|决定性区别|
|---|---|---|---|
|2　持久 INT8 权重|部分|部分|整数偏置和限幅能证明持久扰动，缺浮点参考、重新定标与重编码证据|
|9　激活饱和|一致|一致|按缩小的尺度重新做除法和裁剪，并把新尺度传给真实投影。离群输入来源未证|
|10　批内共享|一致|容量 1 未触发|有效区间属于不同请求。共享后正常值合码。另查实际同批数|
|10　逐行放大|一致|一致|按原尺度乘 64 再编码，单请求可触发。没有改造输入分布|
|11　激活错误重量化|部分|部分|以放大后的商改码，保留输出尺度。旧参数 0.5 的用法还缺依据|
|20　缓冲替换|一致|一致|同一调度段的末行临时读取前一行编码，不外推成地址错误或精度降低|
|21　持久尺度|一致|一致|主副本与派生对象都改写并恢复。直接读者只认实测的主尺度|
|31　尺度传递|代理|代理|激活逐行乘数错误，权重未重量化，两侧 INT8 改码数均为零|
|37　局部取整|部分|部分|固定输入和尺度的 floor。原配置写 trunc，负分数给出反例|

Qwen4 计 5 一致、3 部分、1 代理。V4.1 计 4 一致、3 部分、1 代理。按模型和变体计数，第 10 行按库行统计时只计一次。第 31 行旧版命名与第 37 行旧配置均保留。历史结论的版本与当前实现分列。两份表中的现场资格保持空缺。

## 证据如何关联

[目录和实现摘要](catalogue.json)对应已安装的 0.5.0.dev2026121503，SHA256 为 `7927a37d70666073fee89c797bf868ca55aa2eb0310f60b937d0495b5067ae32`。每个源码简称对应的完整路径和 SHA 见[审查索引](source-index21.json)。下文产品文件在 fault_injection/b3 下，控制文件在 dcatpfi_tools 下，框架路径相对 vllm_ascend。两份专项原件 [r5](r5-review.json) 和 [v7](v7-review.json) 运行 dev1501，取同一公开名下 mode=dcat 的两 rank、两波读写、恢复和审计，表中计数示例用 rank 0 的首个有效多行样本。r5 的 CFE 补证 [r6](r6-review.json) 保留 [21 首错](r6-drift.json)。持续消费和切换由 [n2](n2-review.json)、[vn2](vn2-review.json)、[带载](nload1-review.json)独立证明。[测量复用](measurement-reuse.json)只关联未变化的计算和测量依赖。开发观测与原生回执分别存档。未采整段 logits。专项 dcat 中 Qwen4 的 21 回答变化，V4.1 八项均无回答变化。原生各路线效果见 [batch1](batch1.md)。

审查程序核对原文、目录、实际安装、原回执 SHA 及完整记录，逐项读取上表的人工裁定。不同部署、缺 rank、换站点、参数改变或审计缺失不继承裁定。未改生产制品。重复证据按模型、变体和准确版本查阅。旧包结论仍归旧包。

## Qwen4 的选点与读者

1. service_profiles.py:23–61 和 service_worker.py:37–75 选择 V2 第 3 层 self_attn.qkv_proj。该站点在 field18 及本次真权重中有独立动态 INT8 投影，输入宽 2048，TP2 每片输出 4608，NZ29 存储独占，尺度一一对应。输出再拆为注意力输入送归一化、位置旋转及缓存和注意力计算。index_qk_proj 属于索引分支，o_proj 是另一切分方向。换其中任一站点都会改变传播范围。层号来自受审实例，其他层不能由后缀自动匹配。
2. models/qwen4_exp/qsa.py:1349–1391、1688–1754 的 AscendQwen4ExpQSAAttention 与 qsa_projection_quant.py:15–45、48–112 决定动态量化是否共享、是否合并投影。A2 可在一次 prepare 后把同一对码和尺度提供给主投影及索引投影，主路可直接进 quant_method.apply，较大行数另查父类。A3 对应 qsa.py:596、1709 使用模块调用，满足热路径条件时可删除独立索引投影，拓宽主投影。device/hardware_profile.py:422–482 及现场量化方法共同决定分派。实际调用须以现场对象和真实参数核对。新路径宽度、索引切片、偏置、平滑和额外读者均需复核。
3. quant_squeeze_v2.py 的 dq、qmm、_paired 只把当前执行帧的量化结果与目标权重、主尺度对象配对。它能证明目标 QMM 使用私有输入，不能证明同一动态量化生产者的其他消费者都发生改变。第 20 行在共享底层缓冲上临时写，当前同流调用返回后立刻复原，异步旁路读者需单独排除。不能用旧宽度套住合并投影，或把独立的小样分支当作热路径证据。

## DeepSeek V4.1 的选点与读者

1. service_profiles.py:23–61、quant_squeeze_v1.py:14–47 选首个同时是 KV 源且压缩比为 2 的索引源，小样落在第 1 层 self_attn.indexer.wq_b。核对 DeepseekV41Indexer、输入 1280 和输出 32×128。主注意力的 wq_b 是另一投影，weights_proj 计算索引权重，改它们不能证明 qr 这一条链。复制投影每个 TP 成员都应有完整权重，禁止按 TP8 再除 8。
2. models/deepseek_v41/indexer.py:37–75、157–306 的 ReplicatedLinear 接收 qr，project_query 投影后分头、局部旋转和查询量化，select_projected 做稀疏选择。attention/dsa_v41.py:444–460、636 附近还计算辅助流权重并使用选择结果。QMM 读取仅证明直接消费。索引、稀疏注意力及最终回答是否变化分别记证。A3 的实际源层、融合分派、EP 组和闭源选择器待确认。
3. quant_squeeze_v1.py:53–110 关联模块 forward、原始输入和本次调度。quant_squeeze_v1_rows.py:18–末尾检查有效区间，局部行数与全量不符时拒绝。容量 1 的 64 行不构成 64 个请求。第 10 行跨请求分支未触发，保留容量 8 预检，不能将预检计为合批或 A3 验证。

## 共同计算、反证与恢复

- quantization/methods/w8a8/w8a8_dynamic.py 中 AscendW8A8DynamicLinearMethod.apply 在 Qwen4 的 104–152 行、V4.1 的 94–142 行。传入 prepared 或执行 npu_dynamic_quant，真实 npu_quant_matmul 消费 x1、x2、scale 和 pertoken_scale。process_weights_after_loading 处理转置、NZ 和派生尺度。quant_squeeze_join.py:60–末尾校验生产者、权重、尺度、有效区间与参数，再执行一次真实调用。跳过不算命中。若融合绕过这一对算子须停止沿用。
- 2、21 的 PersistentOperands 在 service_projection.py:79–末尾。开启时各写一次，2 按 INT8 加 96 并裁剪，21 统一替换为最大绝对尺度的 64 倍并同步存在的 FP32 副本。storage.py:135–末尾按物理或稠密区域原址逆序恢复。指针身份、实际读取、before 与 restored 摘要分别检查，派生副本写入不等于直接读取。
- 9、11 在 primitives.py:113–131 按真实激活重新计算 INT8，区别在输出尺度。10 在 quant_squeeze.py 的 _encode、transform 仅合并有效行取 absMax/127 或各行按 s×64 编码。quant_squeeze_evidence.py:15–47 仅统计同一 token 内原码不同、新码相同的元素对，不能跨尺度池化。共享、逐行、旧版只传错尺度三条证据分开。
- 20、31、37 在 service_projection.py:28–77。20 跳过单行区间，quant_squeeze_join.py 在 finally 逐行复制回原址并校验。31 仅传 s/256。37 只在原码等于 round(x/s) 的位置换成 floor。未修改全局取整。主要反证分别是跨序列、量化码未变及负数与 trunc 不等。
- service_control.py:39–89、129–末尾与 service_worker.py:76–末尾逐组排空、解绑、核对原址、缓存处理、空闲审计和新业务请求。Qwen4 前缀与异步开启，V4.1 本小样均关闭。普通路径关闭后不得保留绑定。状态不明继续隔离。输出偶发差异单列，不能替代任何状态证据。

## TP8 与影响范围

已从 wheel 读取 service_profiles.py 和 service_worker.py，并与安装回执比对。q4-tp8 与 v41-tp8-ep8 均为 trial=False。resolve_sites 在选点前拒绝，dcat_service 在状态切换前再次拒绝。八进程正负例的站点由测试模拟，不能证明这两处可达。现场还缺镜像、设备、最终参数、有效角色与逐 rank 分片的绑定。独立只读普查可以提前做。隔离实例试验须另行绑定已审查的实例、允许项和生命周期。普通入口保持关闭，禁止通过开关全放开。

改判工具与说明可离线验证。若改变两模型共享的绑定和恢复，17 项都在影响范围。只调整 QSA 选点时覆盖 Qwen4 的 9 项，V4.1 索引源适配覆盖其 8 项并独立补测共享尺度。仅增加试验入口时须覆盖显式授权及无授权的拒绝，现有 TP2 成果按实际依赖差异核定。以上均不改变已发布标签、现场 ELF 状态或资格。

### 目标镜像补查

原四份归档未含 .cpp、.cc、.c 实现。补查镜像内框架 csrc、_cann_ops_custom、CANN 扩展与链接实际目标，详见[源码及镜像 SHA](source-index21.json)。其中 q2、v2、v3 的 liboptiling.so 分别解析到本镜像的 libcust_opmaster_rt2.0.so，独立记录实际摘要。Qwen4 A3 此后已完成 [17 层校验与导入](q4-a3-import21.json)，并补取 1978 个 C/C++ 源文件，详见[增补审查](source-review21.md)。Qwen4 A2 的 cann_ops_transformer/csrc/attention/lightning_indexer.cpp:131–213 把两返回值和候选分支分别转发到 aclnnLightningIndexerV2 和 V3。mc2/all_gather_quant_matmul.cpp:147–155 暴露另一契约。csrc/attention/rms_norm_dynamic_quant/op_kernel/rms_norm_dynamic_quant.cpp:19 是融合入口。均不能当成当前独立 QMM 的内核执行证据。第三方 examples 下的 quant_matmul.cpp 没有成为本次真实消费者的依据。独立 QMM 下层实现未由这些文件证实。

[V4.1 A3 参数核验](tp8-v3-r2.json)使用已发布验证脚本的并行与 Engram 参考参数、原生 serve 和新插件，只读挂载配置。验证算子 schema、插件和 CFE 三操作的结构，确认 dev1503 仍在选点之前拒绝全部九个变体。没有现场权重加载和八卡执行。实际部署参数、读者和资格均待核实。

## 2026-12-21 · 固定工具与单模型清单

蓝区 dev202 的[独立校验索引](model-preflight-dev202.json)记录同一产品与客户端、两份单模型文件和本地复核包的 SHA-256。分发状态为未发布。工作树下 `.codex-tmp/r1-qsa-20261221-202/` 保存构建与回放原件。仅使用本次 `paired-accept-review.pyz`。从独立可信记录核准各文件摘要后，离库预检可在无推理框架的临时环境执行。

```text
python -I -m pip install --no-index --no-deps <wheel文件>
python -I paired-accept-review.pyz check-model --profile <q4或v41> --input <单模型文件> --expected-sha256 <已核清单摘要> --wheel <wheel文件> --expected-wheel-sha256 <已核制品摘要> --metadata <本地模型元数据目录>
```

开发侧 `tools.service_validation.projection_manifest export-model` 从已装工具导出指定单模型。预检可单独重算该模型的量化键、分片与读者声明，不要求准备另一模型。缺少 `--metadata` 时无本地元数据结论。核 wheel 时检查其摘要、实际安装源码和两份内置资源。内置与外部声明来源分别登记。清单使用工具 API 1，只读，不能指定任意模块回调、修改语义、提供许可或要求在线恢复。

| 验证范围 | 已复核 | 边界 |
|---|---|---|
| Qwen4 | 配置、量化描述、权重索引三份原件。两组、四成员，20 个 QSA 和 40 个专家逻辑位置。11 种非投影角色的路径与有序层轴一致，互换两层即未核实 | 使用真实元数据和模拟模块。读者依赖数不代表调用次数 |
| V4.1 | 公开 1214 的四份原件，含量化配方。两组、十六成员，主查询 40、索引 8、共享上投影 40、共享下投影 40、路由专家 40 | 非投影层表尚未登记。无法认定 .88 的 0.34 实装或真实 EP 通信 |
| 合成第三模型 | 新身份、根路径、层数、角色名和共享关系。单分支 2 个写者，多分支 6 个逻辑位置、4 个物理写者。CPU 串起文件、对象绑定、计划、安装、状态、清理及重放 | 线性适配器复用已安装计算，使用测试读者和恢复策略。没有新模型写入许可 |

`bundles-replay.json` 验证一次安装的两次独立预检。每模型分别拒绝错误 profile、清单摘要、wheel 摘要及元数据漂移。另见 `q4-bindings.json`、`v41-bindings.json`、`lab-preflight.json`、`case-index.json`。控制端复核覆盖错代、缺员、对调、安装不一致、绑定缺失和清单变化，区分可解析、只读绑定、真实消费者与恢复。已注册 Q4/V4.1 的角色与布局仍按已审模型约束。新增模型只在现有适配器能表达的只读范围内复用 JSON。新接口、融合中间态或 ABI 需另核，不能仅凭清单启用。
