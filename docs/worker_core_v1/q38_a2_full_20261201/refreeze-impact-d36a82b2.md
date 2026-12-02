# 获批修正候选影响分析

源码提交 d36a82b232ebfcef398b8d3f04e64d913b9f5ada。49项真实入口普查全部通过后，产品SHA 730b2e9b5c341c41f56f0873cc924a7d4ada94be4071c24bec6b3b58b0352c9d 已锁定；冻结记录frozen-implementation-730b2e9b-20261202.json。所有49项仍须在此身份下重新完成注入与恢复验收，未授予最终资格。

对照旧冻结57943a09，652个产品文件中650个逐字节相同，3个Native ELF全部相同。逐文件证明：experiments/q38_a2_full_20261201/refreeze-approved-byte-comparison-20261202.json。产品只改以下2个获批文件。

| 文件 | 触发条件与影响 | 保持的边界 |
|---|---|---|
| src/demoncat/runtime/vllm_ascend/worker_extension/persistent_cli_capabilities.py | 显式补入第14行8个KV名称和第40行2个名称；真实Worker能力查询能向Host/dcat返回已配置的候选 | 原4个权重名称不变；无前缀/通配匹配；未知名称仍无能力；查询不安装许可、不开启provider；本次仅串行1024上下文/4token/seq1部署 |
| dcatpfi_tools/consistency_gate.py | 对external.row12_lm_head_weight的非目标词表rank，允许真实observed>0但其余7项为0的守卫记录 | 必须有实际词表区间、唯一归属rank、无重叠、完整fault调用守卫、明确目标token10/11/12和拒绝原因；假守卫、假写入、缺观测均拒绝；其他机制仍eligible>0 |

KV能力查询和4个已有权重项共用capability函数，均须重新通过真实产品入口。其他公共、外部v1和通信能力的查询不走这份KV名单。consistency_gate是所有最终登记项共用的产品审查器，所以不能借用旧身份通过数：仍要求全49项新身份回归和按类别+实际部署身份补足跨进程证据。

机制、算子站点、Host/Worker生命周期、租约、字节恢复和第三方软件栈均未改。本次没有扩展模型范围，也没有修改旧冻结文件或标签。

工具改动单列窗口tool_manifest：独立金丝雀按完整hidden/logits SHA审查；失败原件始终落盘；只读attach且enable未尝试时不误调用disable；可选观测器清理与严格证据close区分；新增无许可/无enable的49项capabilities和dcat list/show普查。普查不构成注入验收或免许可登记。

CPU记录cpu-1796206889163078400.json：548项，546通过，2项既定跳过，无失败。安装记录install-d36a82b2-check.json：固定A2镜像，无设备/无网络，三个wheel，449个Python/JSON文件逐字节一致，三个CLI入口来自新安装目录。Windows长路径导致的首次本地打包失败保留日志；短暂存目录重建通过，源码没有变化。
