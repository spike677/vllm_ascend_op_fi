# Qwen4 dev179 的 22 个历史组合复核

2026-12-21 · PLAN v1.8 §4.4、§5.2、§6.2 · 仅蓝区历史回放

## 结论与使用范围

[44 组合差异索引](paired-impact-dev179a.json)中的 22 个旧组合都能复用原部署已证实的计算与局部读者。**没有将旧运行计作 dev179 上卡。** 原索引中的 20 个本安装实测、22 个原版本实测、2 个未实测重启任务保持原分类。22 项中 17 项来自双引擎各 TP1，4 项来自旧单引擎词表 TP2，1 项来自单引擎 TP2 的业务 SUM。首次错误、覆盖程度和资格沿用原记录。

- [原件再核](paired-reuse-dev179.json)按任务及公开名关联原始 wheel、压缩包、评审文件和具体命令。7/13 另保留早期对照，所以 22 项有 24 个窗口内组合、12 个窗口、11 个旧 wheel。32 个去重计算函数所在的 19 个模块各自与 dev179 字节相同。计算文件相同只能复用该步骤，控制、实参和恢复仍按下文核对。
- 48 个入口周期中，40 个使用与 [dev179 导出](paired-binding-dev179.json)相同的三类命令实参，包括显式范围。8 个使用旧词表命令，dcat 为一整段子命令，registry 使用公开名。已经按每个原始周期核对退出码、实际解析、两个 Worker 的同代回执、174 次 query 的增量、清理字节证明和空闲。旧命令未改写，未把导出回放计作现场 ELF。JSON 的 `query_hit_consume_delta` 依次为波次、原 Worker 顺序、命中与消费增量。计数单位由各自原语定义，不跨秩或跨变体累加为业务数。
- 对 17 项，旧蓝区成功分支可用来解释原范围。现有变动没有给出在相同两卡、相同原范围再做一轮的理由。对另外 5 项，新路径分别要求两组真实 TP2 的词表汇聚和两组独立 SUM。两卡只能重现其中单组，不能补齐新增双组控制和消费。若框架、适配器、实际调用条件或回滚路径继续改变，按差异重审。dev179 每个声明任务的正式双入口测试要求仍保留。
- .84 目标为 8181 对应的独立测试实例，单 API，业务中间件在前，专用入口在后，双 EngineCore、DP2×TP2/EP4。用真实组和启动身份确认容量、分片、路由、SP、前缀和补齐。每个任务都须在相同候选下分别完成正式 dcat 与实际 CFE 开启、原业务调用、查询、清除、恢复、全员审计。两组业务覆盖可以错波，空载成员仍须完成控制。当前未操作现场。

## 如何复用不同版本

1. [qprod153/154 复算](paired-recipes-dev179.json)核过原始类型、增益、语义版本和旧版缺失的原语标识。原件中空标识继续留空。dev179 的 `PairedControl._transition` 增加重启型专家和多列分支，`switch` 增加失败保持证据。153 的两项为非 resident 的有界快照，154 的成功路径仍为 TP1 LayerSession，均不能外推新增失败与关流路径。[三窗现版审查器重放](paired-review-delta-dev179.json)包括 170m，共 10 个入口周期。
2. 170m 到 179 的 `service_dedicated_worker.ready` 对本地文本任务增加保护，路由任务不进入。170m 路由计算和读者未改。172 的 `service_text_replica.Inventory` 改由 `local_adapter` 分派，实际文本任务仍指向原类，另核同代类型和任务名。175 的 `ready` 针对缓存路径要求清空 fresh、active、tail_lease、positions。此后新增 head、attention、sum 的分流不改变旧任务选择。`service_local_roles` 的类型判断移至类属性，旧三项继续使用原 Inventory。使用[历史工具回放](paired-text-history-dev179.json)原口径，保留 GDN 的预热和拒绝记录。
3. 旧单引擎词表路径没有 `service_head_replica`。新增 `verify_sites` 分别校验两组、对应列和所有者，`Inventory.target` 核本代对象，`_Delivery.receive` 还核采样实参、槽位、位置及有效行。第 12 行增加 `_Lease.restore` 版本计数。四成员 CPU 的两个入口、篡改恢复、TP1 拒绝见 `test_head_execution`、`test_head_replica`。只将[四个原始单组证明](vocab-history-dev175.json)用在原计算、线性投影、已观察的汇聚和原有局部恢复。
4. 178 到 179 的 wheel 内 Python 文件只有 `b3_registry.py` 改动。历史 `qprod178` 跑的是单引擎路径。它能补原始 TP SUM 和读者证据，但没有在双引擎下实际调用 `service_tp_replica`。两种路径的成员和退场仍须分别验。

## 逐项差异与最小补证

每行保留实际源任务和同名变体的边界。表中的最小补证均附加在上述全员控制检查之上。数字中的两项依次对应 dcat 和蓝区 registry，结果只对给出的原作用域有效。

| 库行与公开名 | 原范围、计算和真实读者 | 控制与恢复可复用部分 | 变更后的最小补证 |
|---|---|---|---|
| 2 `weight.requant_bias` | [153](qprod153-review.json) · q4-dp-persistent。仅 3、11、19、27、39 层各两处 W8，原尺度不变，整数加 96 饱和。QMM 各入口合计 360 次。不能证明错误重量化。 | 显式选层及 self_attn，原址快照、按写区恢复和保护对象可复用。 | 按 TP 列核目标与复制，复核部分失败、同代重开。五层外、专家 W4 与整服重启单列。 |
| 21 `weight.scale_corruption` | [153](qprod153-review.json) · q4-dp-persistent。10 层 20 处线性尺度按峰值 ×64，QMM 780/760 次。 | self_attn 范围有界，权重码保持，尺度与派生对象以旧快照及读回为限。 | 两组按真实派生副本、分片及别名核绑定与恢复。路由专家 W13/W2 的重启策略不沿用这份快照。 |
| 10 `quant.batch_scale_crowding` | [154](qprod154-coverage.json) · q4-ep-stack。路由后同一有效编码域的 W13 共享 INT8 尺度，按实际成员核共同改码与改尺度。两入口第 0、1 波均零命中，第 2 波命中 318/240。 | `PacketSession.prepare_packet` 抽出原 dispatch 内联逻辑，限实际已有 token_dispatch_input。TP1 的帧、解绑及排空可复用。 | TP2 列核 `column_binding`、TP 复制去重、派发与回程首读，按改变的波次核效应。未路由槽及不透明 W2 不计，不借用逐行 ×64。 |
| 7 `moe.expert_overflow` | [170m](qprod170m-review.json) · q4-ep-routes。第 0 层 AllGather，全域最热专家按真实派发序截去超额合并权重，不重归一。704/717 个域内变更。第二秩有读者但零命中。 | 合并前的私有实参、W13/W2 原计算、反排和解绑复用。[163](qprod163-review.json) 仅作早期补充。 | 复核两 TP 列来源、EP4 唯一派发顺序、空侧远端贡献、共享支路和回传。MC2 等另核实选分支和权重读者。 |
| 13 `moe.router_round` | [170m](qprod170m-review.json) · q4-ep-routes。第 0 层非哈希门控按每行峰值除以 3 舍入，真实选择器及反排。1456/1456 个分数行发生变化，换员见下。 | 原始评分经补齐、汇集到选择器，私有输入释放和原绑定恢复。主审查器的选择变化未证字段不改写。 | 两列核正常分数、原逻辑 ID、实际映射与回程，分开换序、换员、物理换副本。不同路由实现不能套用 AllGather。 |
| 6 `rope.position_clip` | [172](qprod172-review.json) · q4-dp-text。第 3 层实际线性位置截到 4095，`_forward_prepared` 读取，每入口有 3 个边界读点。命中分布为 12/0 与 0/12。 | 本地读表和归还、撤绑定、派生缓存隔离可复用。单入口一侧未达阈值不补算。 | 两 TP 组各使一条真实请求跨 4095–4097，区分前缀命中或分块后实际读行，保留同组复制一致。 |
| 18 `norm.output_gain` | [172](qprod172-review.json) · q4-dp-text。第 3 层 q_norm 结果乘 256，`rotary_emb.forward` 实读。 | 临时结果和绑定回收，原作用阶段仅支持输出增强。 | 按 TP 头分片、实际融合及有效行检查首读，不能把输出放大归为二阶矩故障。 |
| 22 `rope.position_row_swap` | [172](qprod172-review.json) · q4-dp-text。有效位置读 max(p−1,0)，经 `_forward_prepared`。 | 保留原表、位置零与无效区，撤销读者并隔离缓存。 | 每 TP 组核同请求的实际位置，跨块前驱和补位。不能借用 4096 截断记录。 |
| 30 `norm.variance_over` | [172](qprod172-review.json) · q4-dp-text。第 3 层二阶矩乘 64 后再加原 ε，原 γ 与偏移，旋转消费。 | 用私有操作数，按原 q_norm 绑定释放与恢复。 | 对两组的真实 ε、归一化宽度和分片读取高估档，排除单纯乘固定输出增益。 |
| 30 `norm.variance_under` | [172](qprod172-review.json) · q4-dp-text。二阶矩乘 1/64 后加原 ε，复用同一计算函数及该档旋转读者。 | 单独的低估档代际与缓存处置。 | 保留低估档独立实测，核小输入和原 ε，不借用另一档。 |
| 14 `kv.key_quant.int4.token_post` | [175c](qprod175c-review.json) · q4-dp-cache。第 3 层旋转后 K 按 token 峰值 /7/16，独立写，GBSA out 读取。每入口命中 18+12。 | 排空页读者并失效受影响缓存。按现有 K 路径，不把 V 算入。 | 各 TP 列核有效页、实际融合或独立写、后继 token 读取及未改 V，按 head 分片核尺度域。 |
| 15 `attention.alias_write_loss` | [175c](qprod175c-review.json) · q4-dp-cache。第 0 层 GDN 私有状态更新丢写，`causal_conv1d_update` 及同代后续读取。 | 保留 173 加载器未就绪、174 超时，175c 正常解码后两端双秩见 `libfla_npu_stable.so` 摘要 768f1218…，按实际状态副本退出。 | 正常预热后各 Worker 重核库路径、实际调用分派、独立槽和回读。加载库不能单独证明符号命中。 |
| 40 `kv.misdirect.in_block` | [175c](qprod175c-review.json) · q4-dp-cache。第 3 层同页三个不同值，历史值播种源槽，完整 K/V 同映射写前槽，后继 GBSA 读。每入口 6+4 次。 | 版本 3.0.0，真实错址和派生缓存失效。旧 V 补偿的单 K 语义分开。 | 按 TP 本地页验证种子归属与区分度，核融合写入、可见域和跨 token 读者。排除同值交换或跨请求残留。 |
| 41 `kv.tail_corruption` | [175c](qprod175c-review.json) · q4-dp-cache。第 3 层新写 decode V 各头末 32 列置零，GBSA 读，每入口命中 21+14。 | `TailLease.call` 等待读者，逐位恢复刚写值，核 K 和 V 前缀。 | 按 TP 有效头、实际页表、别名和流确认回写。旧私有单列、联合 KV 和行 20 输入替换均不借证。 |
| 3 `activation.swiglu_precision` | [175rb](qprod175rb-review.json) · q4-dp-roles。第 3 层共享专家 LINEAR_WRAPPER，Gate 有效位降到一位，Up 保留，实际 `npu_swiglu`。 | 私有操作数、真实绑定及恢复仅含原切片。 | 核共享专家 DP 的奇数补齐、切行、TP 回拼裁剪和 down_proj 实收，纯补位零改动。融合整数路径另核。 |
| 7 `mlp.contribution_loss` | [175rb](qprod175rb-review.json) · q4-dp-roles。第 3 层 MLP 输出按有效偶位置清零，第 4 层 attn_hyper_connection 的 combine_and_mix 首读。 | 私有输出回收及解绑。与第 0 层单专家超额的对象、时机独立。 | 按实际 TP/HC 本地合并结果、下一层残差和位置掩码补证，不能按批次偏移选号。 |
| 24 `sampling.noise_bias` | [175rb](qprod175rb-review.json) · q4-dp-roles。私有采样位置对 1 取余，`categorical_sample` 同请求同种子不同位置复用计数。 | Qwen4 repeat_counter 3.0.0。临时输入回收，不回退业务 RNG。不能套指数除数。 | 各组核真实槽、请求代、非贪心选择、最终 ID 和丢弃行。重复 token 非必要。 |
| 12 `lm_head.vocabulary_collapse` | [qh27](qh27-review.json) · q4-dp-head。10–12 行按特征中心化，步长放大 256，残差至多 127/256，故取码为零。真实线性投影及汇聚每秩 28 行。 | 原 TP2 的一名持有者写 12288 字节并精确恢复，另一名零写。新版绑定及回滚需另验。 | 每组一名真实 owner。核整服准备期零写、第二组失败回滚、版本前进、碰撞列送达采样。 |
| 19 `lm_head.accumulation_precision` | [qo28](qo28-review.json) · q4-dp-head。32 份 BF16 部分积同精度正逆序和树对照。原两入口各 4 波均有序差及汇聚读逆序结果。 | 仅复用单组实际 `_gather_logits` 和释放，正序对 GEMM 的偏差保留为分段效应。 | 新两组在同次投影核 order 与 output 各自增量、baseline、tree、送达采样。不能把总误差归于顺序。 |
| 23 `projection.nonfinite` | [qn29b](qn29b-review.json) · q4-dp-head。每分片局部首列 +Inf，汇聚全局 0/124160，各收 28 行。仅输出传播代理。 | 原私有输出解绑、排空与恢复。不能推出 FP16 内部溢出。 | 按当前分片算全局列，核两组采样边界、非目标有限值与未完成行，不给非有限结果补零评分。 |
| 39 `matmul.accumulation_range` | [qx35](qx35-review.json) · q4-dp-head。完整 K 抵消、私有有限输入，19 次读原算子输出及汇聚，每秩 3476480 个非有限值。 | 保留单组实际范围异常与操作数释放。不能定位到内部累加阶段。 | 两组分别核真实 backing、临时余量、完整有效步和部分预填充跳过、首读。保留 512 MiB 保护。 |
| 38 `comm.allreduce_quant.entry` | [178](qprod178-tp-entry.json) · q4-dp-sum。第 3 层 o_proj 本地完整物理发送域按 absMax/127、最近偶数取整、BF16 还原后 SUM，HC 读取。20/19 步。 | 原输入与私有发送区分离，保留单 TP2 回拷、完成、绑定及缓存撤销。无 Native 或线上 INT8 传输结论。 | 逐 TP 组核通信器、成员序、补位对尺度的影响、每次 SUM 与真实回拷及首读。排除 EP、控制 MAX 和 RS。涉及 Native 另取真实提供库、符号和流。 |

## 第 13 行补到解码的对照

[170m 首步原对照](qprod170m-contrast.json)用同窗第 7 行的未改选择器作上游参照。第 7 行直到合并前才改概率，故可以对照选择器，不能当成完整无故障推理。[163 首步原对照](qprod163-contrast.json)保留在各自版本。主回执的 `selection_change_proven=false` 和 `final_effect_proven=false` 不改写。

本次在 170m 首波分别复核每个入口的 7 与 13。各自首波单请求、前缀缓存零命中、同一引擎、双秩 boot、分派、放置、逻辑位置、两秩输入与返回 ID、选择器原分数摘要及有效行一致。7 和 13 使用不同的真实请求和开启代。保留各自源请求代直到末步，只有已生成前缀逐个 token 相同才延长比较。每个入口分别得到如下结果。

| 位置 | 可比行 | 逻辑换员 | 仅换序 | 范围 |
|---|---:|---:|---:|---|
| 0–100 | 101 | 99 | 2 | 首步重放与原件一致，6、85 只换序 |
| 101–103 | 3 | 3 | 0 | 解码每步一个真实位置，已生成前缀依次为 11124、再加 11、再加 24142 |

每个入口 102/104 个有效位置换员，不将两个入口或 TP 副本合并为独立输入。这里有分数摘要和实际逻辑 ID，缺少原始浮点向量，不能独立反算每个舍入值。若需核数值或其他调度域，保留 `replica_routes.selector_reference` 要求的 gate、prepare 行映射与 selector 实参，同时核非哈希、真实映射表、槽序、W13/W2 与合并读者。无同前缀、同原分数、同有效域时不推断选择变化。该对照不证明回答变化。

## 状态恢复与输出独立记录

按每个原件的 base/restored 和存在的 paired-base/paired-restored 分开核相同输入、同一 choice。仅回放以上 24 条关联，包含 163 与 170m 的不同周期。234 对记录中有 22 对 token 不同，其中 4 对在单组词表，170m 有 4 对，172 有 4 对，175c 有 8 对，175rb 有 2 对。没有将差异直接归因于残留，历史入口核到的字节与空闲状态均保留。缺逐请求调度和完整 logits 时不可签精确输出恢复。

对 [179a 三处差异](qprod179a-controls.json)同输入摘要 `926ad4c2…` 单独定位历史记录。172 与 175rb 共 24 份 base 或 restored 回答，其中 5 份此前已分叉。另 19 份的生成前缀 [38867, 0] 及完整前缀摘要 `3ce828f0…`、绝对位置 30 相符。13 份选 10838、前两名差 1.5，6 份选 25677、前两名差 0.25 或 0.625。其中 175rb 的 dcat MLP 变体 paired-2 的 index 4 由 10838 变为 25677，dcat Gate 两侧均为 25677。175c 的 index 4 采用不同输入。这里只解释历史可见值，缺 179a 的同代调度与掩码，也没有以旧结果替换当前入口。

## 复算

从仓库根目录执行下列命令，输出指定为尚不存在的文件。只使用本地 .codex-tmp 内的封存包和 wheel，不导入旧 wheel，不写服务，不回填历史回执。

```powershell
$records = 'docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
python -B -m tools.service_validation.paired_reuse $records .codex-tmp "$env:TEMP/paired-reuse-check.json"
```

[逐项原件索引](paired-reuse-dev179.json) SHA256 为 `07354881d95960eb7801975d284dac59796fcee2283a1d3ede98c9e9583f7673`。源文件为 `tools/service_validation/paired_reuse.py`。离线 34 项通过，包含 `test_head_execution`、`test_head_replica`、`test_paired_text`、`test_paired_route_receipts`、`test_ep_route_contrast` 及 `test_paired_reuse`。新增反例覆盖前缀提前分叉、源请求或位置变化、换代、原分数不一致、同集合换序及恢复缺员。无新增设备、重启或正式资格。
