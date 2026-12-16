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
