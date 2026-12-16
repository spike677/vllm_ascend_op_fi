# V4.1 索引传播专项 vi22

四层量化小样、A2 TP2/EP2、容量 8，前缀缓存关闭。首个索引源在小样第 1 层。只比较每个输入完整预填的末行，按 rank、前缀、前向、同批成员和 choice 对齐。未经同样核对，不能外推其他行、其他层或完整权重。

|变体|可比末行数（含双 rank）|QMM 实参变化|QMM 输出变化|TopK 换员|MLA 输出变化|生成 token 变化|
|---|---:|---|---:|---:|---:|---:|
|weight.requant_bias|12|weight|12|0|0|0|
|quant.saturation|12|qmm_codes,qmm_scales|12|0|0|0|
|quant.batch_scale_crowding|0|预填未同批|未触发|未触发|未触发|未触发|
|quant.scale_overestimate|12|qmm_codes,qmm_scales|12|0|0|0|
|quant.activation_requant|12|qmm_codes|12|0|0|0|
|projection.input_buffer_swap|12|qmm_codes|12|0|0|0|
|weight.scale_corruption|12|weight_scale|12|0|0|0|
|quant.scale_transfer_corruption|12|qmm_scales|12|0|0|0|
|quant.rounding_bias|12|qmm_codes|12|0|0|0|

64、1024、1025、1026、1536、64 个输入 token 的末位置分别为 63、1023、1024、1025、1535、63。两 rank 各自可见 32、512、512、513、768、32 个压缩位置。1026 和 1536 均存在筛选余量，实收 512 个不同 ID。8 个可比变体的 QMM 输出、索引 query 和 query_scale 摘要改变，QLI 原序列、筛选后 ID、选中 KV 和 MLA 输出摘要均未改变。未取得 QLI 排名前的完整分数。各次清理后对应末行的所有已采操作数与首次 OFF 相同。状态恢复另见逐 rank 审计。

共享尺度在 1536 预填时实收本题一条，后续解码存在真实合批。每 rank 5 次调用、3 次命中不能证明长题预填时与另一序列共享。只补此变体。

首轮离线报 FINAL_COUNTERS，旧复核器只计了常规请求。按试验清单摘要核对独立协议后，逐段补核 6 组附加请求的计数增量、同一绑定及关闭回执，保留原始归档。

归档 SHA256 `b4c8ccf7a8597dd9fc54a6b6b7d66fd2248c6d3599e2da07674928e99df60b43`。

制品 SHA256 `a7214c30b819b0e5faf144a86ee64191552c547f7cb91785cc1356114aa6cb0e`。

详见[协议](vi22-index-protocol.json)、[测量及审计](vi22-review.json)、[复原只读](vi22-scope.json)及[映射库](vi22-decode-mapped.json)。本专项只用于补证。

## 12 月 16 日共享尺度补查 vi22p

[原件逐项对齐](vi22p-alignment.json)按两窗原件 SHA、rank、真实前向、输入、位置和设备槽核对。原窗 9 个变体 × 2 rank × 3 阶段共 54 条 1535 位置记录，补窗另 6 条。60 条的 QLI 原序、准备后数组和 MLA 实收数组均严格为 0 至 511。可见上界为 768。缺少实际候选掩码、排名分数、同分处理与内核路径回执，尚不能区分候选过滤、平局、索引覆盖或快捷分支。缩小模型的身份本身不能解释这一现象。

仅补第 10 行共享尺度。第 5 组请求的 choice 4 为 1536 个有效 token，输入共 8 题，按从零起始的 choice 号记录。双 rank 的 OFF 与 ON 在同次第 2 个前向中按槽顺序处理 1–7 号，目标均位于槽 3。ON 每 rank 两次调用，一次单请求跳过、一次 7 请求命中，两次均消费且无失败。长题末行 QMM 实收编码和尺度、QMM 输出、投影 query、量化 query 和尺度均变化。所选 KV、MLA 输出及首 token 30290 相同。原 vi22 只记录完整预填，原件中未出现的调度步不能推作单请求。

清理后目标槽仍是 3，同批仅有 1–5 号。编码、尺度和 QMM 输出回到原摘要。QLI 键、键尺度、选中 KV 与 MLA 输出摘要不同，批次差异使归因受限。首 token 相同。两阶段长预填触发已证实，三阶段同批对照未通过。保留原判据和八个已完成的长题，不重复开启无关故障。

[实测](vi22p-review.json)、[授权撤销](vi22p-scope.json)、[实载库](vi22p-decode-mapped.json)与同一制品关联。首次离线复核报 `REVOKE_RECOVERY`。Worker 的 final 在卸载前采样，含 5 个绑定，report 在卸载后为 0。复核分别检查撤权、清理、逐 rank 释放、同步、空闲及只读恢复，缺失任一证据拒绝。实测原件保持不变。
