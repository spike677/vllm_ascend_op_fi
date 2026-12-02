# EFFECT-RAW 分类接线进度（开发记录）

依据 next-stage-20261202.txt；冻结基线仍为 c6d7f450，最终身份尚未冻结。以下均为 A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2（卡 2、5）开发证据，不授予 A3 或最终身份资格。

| 类别 | 首项 | 当前结果 |
| --- | --- | --- |
| 文本公共入口 | 18.api_half、22.wrong_row | owner A/B/B 三循环开发审查通过；最终身份待回归 |
| 视觉 | 17.spatial_padding | 修正图片关联后三循环独立审查通过；其余 8 项接入同一工具，待最终身份实测 |
| 非有限 | 39.output_proxy | A2 三循环及补强恢复审查通过；最终身份待回归 |
| Native | 20.buffer_substitute | A2 三循环及补强恢复审查通过；最终身份待回归 |
| 持久区 | external.row21_param_perturb | 工具已接，宿主同 owner 重开例外待批准；尚未三循环实机 |
| 通信 | 第 38 行通信入口 | 16-token 工具已接；待持久区首代表之后实机 |

## 视觉首轮失败的确定原因

窗口 p1-1796183116773621648，源码清单 SHA bdf45fe58a1f7c468753f74205d8a66465438dbb877f78fa77979a1996ba3406，耗时 401.59 秒。原 product_http_17.json SHA d94e544e2c95ea32c40ed2f99c45013ba220dfe27a796dab9ea474ed2bf02397。原有两个 owner 完成后，新增三循环在第一个循环的 repeat1 阶段遇到 EFFECT_BASELINE_POSITION_MISSING；尚未 enable，不能归因于故障机制。

固定镜像 sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702 的 vllm/renderers/base.py，文件 SHA d3f748aafa3729fa0a27f29ed7e845e60460148a18c11c893ba02c638e9fd644，在 `_process_mm_uuids` 中明确规定：图片处理缓存为零且 prefix cache 关闭时，改用 `<mm_req_id>-<modality>-<index>`，覆盖用户提供的 UUID。input_processor.py 又将该标识传到 MultiModalFeatureSpec.identifier。因此相同图片的新请求不具有相同缓存标识。

修正仅在工具层：保留 runtime_image_identifiers 作为请求追溯；对 Worker 实际 MultiModalFeatureSpec.data 中 pixel_values、image_grid_thw 及其他字段计算内容 SHA，作为跨阶段图片身份。用真实 API ID、prompt token、处理后图片内容和两 rank 进行关联。命中记录另核对真实 runtime identifier 与该内容身份的映射。未开启任何缓存，未给产品注入人工请求清单。缺失关联保留为明确失败证据，不在模型 hook 中用该审查错误杀死引擎。

修正后 38 项相关 CPU 通过；重跑窗口 p1-1796183841428091651，清单 SHA 01f5885998c8461b36b01b2c7b9e3307d7bde7af4113baef9fd462cce48a3feb，644.63 秒、exit 0。独立拉回审查 effect-visual17-three-cycle-review.json 为 PASSED：owner A=e20ebfa9…、owner B=0e487d5b…，第三循环复用 B；每 rank 每循环 16 次 eligible/applied/changed/consumed/restored，failed=0、changed_elements=294128（自由生成 8 请求和 reference-forced 8 请求）。fault 阶段 8 题 × 4 位置的完整 logits、hidden、命中指纹三循环一致；消费者、区域恢复、金丝雀、OFF/health 和资源归零均有原件。图片编码器只在实际 prefill 调用触发，不虚构 decode 图片调用。

本地原件及 SHA 映射在 evidence/vis01/sources.json；一页总结 2792 字节，SHA 6774aa22f8751ad489732afacbcf56c9d984d5cec0e5125923acbb655ad8292a。该窗口北京时间 11:57:21 开始，12:08:16 结束并解除隔离，没有额外停止外部实例。其余 8 项视觉三循环桥接已完成工具接线，相关 31 项 CPU 通过，不能据此标为实机通过。

下一窗口 p1-1796184541519392133 在卡 2/5 验证 39op；源码清单 SHA e69126b3466d8ca338f4e0423088a9dd3f57268692bedbaaec30e78710a2b1e7，与视觉快照分别登记。

39op 已完成并独立审查通过：effect-nonfinite39-complete-review.json / evidence/nan02/sources.json，981.85 秒，exit 0。owner A=0c4d9fcc…、B=f91742ad…、第三循环同 B 同 Worker；每循环每 rank 的 observed/eligible/attempted/applied/changed/consumed/restored 均 19456，failed=0，changed_elements=19456。三个循环完整 logits、hidden、实际命中位置指纹一致，消费者与三项恢复通过。每循环 64 个 rank-请求-位置记录：每位置完整词表 248320 个 NaN，首次词表下标 0；首次观测模块是 language_model.model.layers.0.linear_attn.norm，不将该模块宣称为 kernel 根因。非有限位置的 NLL/KL 不可用。

原始 effect_39.json 为 422368307 字节、SHA 7c7566e5b132e8ae7b11dbcf789eca7e3a38f20bec4a5d4a8d77c76ebb3772c9；一页总结 2747 字节、SHA d3f909684c8f3febeac7ae638e1f434412e2193bd1ab61d3ab71032147f21537。窗口北京时间 12:09:01—12:25:36；停止卡 5 inplaceuniform、卡 2 op14-op6 外部实例，名称/镜像/完整 ID 见 effect-nonfinite39-window.json；12:25:36 已撤销监控，未修改派发配置。

Native 20 首代表完成：p1-1796185602545014424，清单 SHA 2ff9fbacc6a16b15d78608ce2144f3d5c285377f5c824ed38acce72946b36b96，937.01 秒、exit 0。effect-native20-strict-review.json 独立审查 PASSED；owner A=805cf1fa…、B=c5febe07…、第三循环同 B。每 rank 每循环的 observed/eligible/attempted/applied/changed/consumed/restored 均 21888，failed=0；rank0 changed_elements=1395589，rank1=1395602，三循环一致。8 题 × 4 位置完整 hidden/logits、实际命中指纹一致，repeat1/OFF/health 全量逐位恢复，消费者、区域恢复、资源清零和金丝雀通过。

原始 effect_20.json 为 571089312 字节、SHA 29c9772843abb5b55d9caec0e5528813232192a18dbd7fab102aaa576a5eaf72；来源与逐文件 SHA 在 evidence/nat20/sources.json。整批原件约 650 MB，超出拉取工具旧的 512 MiB 传输预算，已明确调为 768 MiB 有界预算；未删减原件或降低证据门限。窗口北京时间 12:26:42—12:42:34，未额外停止外部实例，结束已撤销隔离，见 effect-native20-window.json。

首轮隔离：北京时间 11:45:17 开始，11:52:09 结束；停止仅占卡 2 的 pt-930-pointwise-inplacenormaltensor-d2 和仅占卡 5 的 pt-930-pointwise-inplacerandom-d5，镜像均为 cann:9.3.0-910b-ttk。未改派发配置、未删除容器；窗口结束停止监控。绝对时间与容器 ID 见 visual-first-window-failed.json。

## 第 10 行旧窗口审查勘误

owner-reopen-scale-review.json 保留旧的 SIDECARS_RANK_0/1 失败结论。原件包含两个验收 owner 和一个独立真实 dcat CLI 冒烟 owner；审查器原先把三个混计。修正审查器后，只有 CLI 机制、owner、rank、资源归零和 audit 全部吻合才允许剥离该额外记录，未知额外记录仍拒绝。

owner-reopen-scale-review-r2.json 重新审查同一原件，SHA b12956a1ffb1e0d15098afd899038406e15f16a8eb550a3d6165bdb6818bb63c；两个 owner 的每 rank eligible/applied/changed/consumed/restored 均为 1216，failed=0，changed_elements=110960，完整恢复通过。它仍是两 owner 旧开发证据，不能替代本轮三循环和最终冻结回归。

## 不变门禁

公共审查器补强：把之前部分记录中独立做的全量恢复核查收进 `effect_recovery.py`，对 baseline/repeat/OFF/health 的完整 hidden 与完整词表 logits、位置集合、有限性与前缀逐一比较；三个循环的基线指纹也必须相同。不能只依赖金丝雀或 API top5。B8 额外要求 repeat2。这是工具审查修正，未改产品机制。

保存的 18、22、17、39 原件均通过补强后的审查，分别见 effect-18/22/17/39-strict-review.json；原件逐文件 SHA 先核对，报告包含审查器所有依赖文件 SHA。每循环每 rank 均为 32 个真实位置，repeat1/OFF/health 全量精确。新门禁的相关 33 项 CPU 通过。原审查记录保留，不覆盖。

B8 调度接线记录真实 `PREFILL_OR_MIXED_BATCH_NOT_INJECTED` 和 `DECODE_BATCH_SIZE_ONE`，检查理由与实际请求数、位置、前向类型一致；未知不适用理由、遗漏 eligible 调用仍失败。44 项相关 CPU 已通过，B8 新三循环尚未实机，不标通过。

2026-12-02 接线补充（尚非全部实机通过）：

- Native 首代表选 20，使用原 d9aa0d94… 库和真实 residual → DynamicQuant → QMM 证据。41 的采集另保留实际 `PREFILL_DIRECT_KV_NOT_PAGED_DECODE` 事件；要求每题 prefill 确有不适用记录、后续每个 decode 均命中，未知理由或遗漏仍失败。相关 31 项 CPU 通过。
- 持久区先接第 21 行：真实区域写入仍只计一次，实际 QMM 读取逐次记录位置，不能把 reader 次数伪装为重复写入。采集通过现有 PersistentIngress；关闭期间的 OFF/health 走可信、独占且排空后的 canary 窗口，公共入口不恢复接流。26 项相关 CPU 通过，宿主重开例外待批准，未做持久区三循环实机。
- 通信入口代表已接 16-token EFFECT-RAW，并保留原长前缀。审查要求 8 题 × 16 位置；不能借用 4-token 记录，也不扩展旧公共能力的生成范围。39 项相关 CPU 通过，尚未实机；原生 HCCL 变体须等首代表通过后接入。
- `effect-nonfinite39-three-cycle-review.json` / `evidence/nan01` 是运行未结束时的部分抓取：当时只落下第一个循环的检查点，缺少 EFFECT-RAW 文件，审查自然返回 `THREE_CYCLES_REQUIRED`。保留这份原件，不将它定性为机制失败，也不覆盖；完成后另抓完整原件审查。

B8 逐位一致，无底噪豁免。非有限结果记录数量、首个词表位置和首次观测模块，不计算 NLL/KL。第 3 行 k=3 是冻结前最后一项机制改动；第 29 行排在 P5 之后。剩余 harness、49 项最终身份回归、16 个跨进程代表、正式 L3/cfe/census/效果表与 P5 尚未完成。

## 持久宿主的待批准最小例外

CPU 原件 cpu-1796184110600927100.json：同一个 PersistentProductClient 完成 enable/disable/detach 后再次 enable，在 1 rank、2 rank 都被 NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT 拒绝。该子类覆盖 enable，未执行父类已修复的 `_renew_restored_cycle`。

已请求允许在 persistent_product_host.py 的 enable 中、设置 bound 之前增加两行：若存在前一循环的非 rollback 恢复记录，调用现有 `_renew_restored_cycle()`。该函数已核对完整恢复、实际子客户端释放、Worker 启动身份，保留原 owner 并创建新的底层客户端。尚未修改该宿主文件。由于当前任务只允许 product_host.py 与第 3 行相关文件变化，批准前保留失败测试，不隐藏或跳过。其余类别的工具和实机工作不受此确认阻塞。

完整 CPU 检查 cpu-1796185449970188200.json：475 tests，2 个有理由的历史 skip；唯一失败测试是本节的持久宿主重开，两个 subtest（1 rank、2 rank）各报一次错误，其余通过。当前门禁为 NOT_PASSED，不能冻结。`git diff --name-only c6d7f450 -- src fault_injection` 仍只列 product_host.py。

最新完整 CPU 检查 cpu-1796186810673905300.json：478 tests，唯一失败测试仍是持久宿主重开（1 rank、2 rank 两个 subtest 错误），2 个历史 skip，其余通过。严格恢复门禁引出的五个登记夹具错误已修复：补齐合成的 baseline/repeat/OFF/health 原件，不改审查规则；另增端到端负例，证明金丝雀通过但缺少 health 全量原件时仍拒绝登记。44 项登记与一致性专项测试通过。当前不能冻结。

## 负责人批准后续（2026-12-02）

负责人已明确批准 persistent_product_host.py 两行最小修复。现已在 enable 的 bound 标记之前调用原有安全重开辅助方法；不重置旧 Worker 客户端的 prepare 守卫，不更换公共 owner，不改持久区域恢复协议。上文“待批准”是历史阻塞，现已解除。

18 项宿主/持久入口专项 CPU 回归通过，涵盖 1/2 rank 同 owner 重开以及恢复不完整、所有权残留、Worker 身份变化拒绝。完整 CPU cpu-1796187045222265700.json：479 tests，477 通过、2 个历史 skip。persistent-reopen-byte-comparison.json 对基线 c6d7f450 的 457 个文件逐字节比较：455 相同，差异只有获准的 product_host.py 和 persistent_product_host.py。

持久 row21 开发窗口 p1-1796187030106448478，源码清单 4b76f42412d40f7a6a72ff6f7a341c871b96f8b91540642f6978927959463194；待原件审查。后续 Native 41/26fia、文本外部项与采样三循环桥接继续工具层接线，不能使用 CPU 结果代替实机。

采样工具显式在真实 sampler 返回后观察指数噪声的消费者，避免读取上一 token 的事件；仅第 24 行启用此分支，temperature=0.8/seed=42，保留真实生成，不做 teacher forcing。记录真实采样得分改变、字节恢复和实际调用位置；不把采样得分称为模型概率，不强求故障前第一步 logits 改变。其他机制仍按原始完整 logits/hidden 与 reference-forced decode 审查。


### 持久区代表项完成（2026-12-02）

批准的 persistent_product_host.py 两行修复已应用。A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2 的 row21 三循环（owner A → B → 同一 B）严格审查 PASSED；真实 QMM 消费者、完整 hidden/logits/命中位置指纹、baseline repeat、OFF/health 和资源恢复均通过。源码清单 `4b76f42412d40f7a6a72ff6f7a341c871b96f8b91540642f6978927959463194`，与 CPU 共有的 666 文件逐字节一致。原件在实验 evidence/pers21，索引保留原始 SHA；审查见 effect-persistent21-strict-review.json。仅开发验证，不替代最终冻结 49 项。

隔离：窗口根目录 `/home/dcat-q38-full-20261201/p1-1796187030106448478`；开始 04:50:30 UTC，停止仅占卡5的 `ptq_112f5b7663f7759c_op14-op6-c00_dev5_slot0_f84aed11`，镜像 `cann:9.3.0-910b-ttk-atk26.7.8-campaign`；控制器确认 isolation_removed=true。开始/结束与完整操作原件随 sources.json 留存。随后启动通信入口 row38 的独立窗口，未与持久区作业同时占卡。

后续工具接线：row2 NZ int8 权重体复用原 v2 生命周期，只扩展 EFFECT-RAW 的消费者与完整物理存储恢复审查；未改机制。其余持久区、通信原生和其他机制仍待各自三循环，不可沿用代表项结论。
