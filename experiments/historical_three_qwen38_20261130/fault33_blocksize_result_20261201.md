# fault33：blockSize 配置路线结论

状态：`BLOCKED_CONFIGURATION_NOT_EXPRESSIBLE`。本轮没有取得两个不同的、由当前 vLLM 后端合法传给真实 FIA 的 block_size，因此没有运行 A/B，未取得故障统计采集包。

实际组合为 A2 / 0.26 / CANN 9.1 / Qwen3.8 W8A8 / TP2。既有运行原件记录的 FIA 为 BF16、TND、sparse_mode=3、D256，本地 Q12/KV2，算子 `block_size=128`。启动日志中的统一缓存管理块 1536 不能作为另一种 FIA 配置。

只读审核当前镜像源码，Attention 后端 `get_supported_kernel_block_sizes()` 仅返回 `[128]`。将原始 `select_common_block_size` 函数取出执行：管理块 64 被拒绝；128、256、512、1536、3072 均选中 kernel block 128。混合模型 runner 依照该大小拆分缓存；调整管理块不会形成所需的两个真实算子参数。源码身份和逐项结果见 `evidence/g0-source-audit.json` 与 `fault33_blocksize_census_20261201.json`。

边界：这不是“CANN 底层只支持 128”的结论。其他页大小在底层 BF16/TND/sparse3/D256 组合上的支持尚未证明；不得把未证明的底层能力当作当前后端已支持的配置。也没有修改后端的支持名单、重新拼装 KV、移植历史 FP16 tiling 或用 28 替代。

确定性开关审核中还发现 batch-invariant 路径会同时改变 weight_nz_mode 等行为；本轮没有为了打开开关而悄然改变量化布局。由于两配置前提不成立，没有将单配置重复、管理块差异或更早层的差异冒充“blockSize → FIA tiling → 首差”归因。

若今后升级到明确支持第二个真实 FIA block_size 的组合，才重新执行：各配置内两遍精确重复 → 第一处差异必须为第一个 full-attention 的 FIA 输出 → 上游层和真实 Q/K/V 输入一致 → 记录 logits 与文本分叉。当前状态是配置路线阻塞，不是已复现，也不是永久不适用。
