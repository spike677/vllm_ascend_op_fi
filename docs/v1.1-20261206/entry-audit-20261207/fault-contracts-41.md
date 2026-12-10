# 41 条故障契约与入口保真等级

本表针对原故障库第 1–41 行；20 项通用能力不计入这 41 行。仅是文档和 schema，不改变运行时准入、配方或通过数。
保真等级相对于所写故障契约，不是历史事故已经复现的证明；缺失的根因和触发条件不补猜。JSON 是事实和候选约束，不能授予 PASS。
原始逐行说明 SHA256：`f6c67a401fc8cef9c39cb39f47ec1b6b424dc0b6d5c2a2f2d1cf0c563edc3f63`。当前实现映射从 catalogue/PUBLIC 自动生成，身份写入 JSON。

入口优先级按每行的对象、时点、读取者与范围、恢复义务选择。同一入口只有四项都成立才可声称等价；不能因为名称相似或输出变化就升格。
家族档案可以给名字、类名、schema 提示；现场结构、数据流及实际调用决定绑定。有歧义就拒绝。

| 行 | 参考故障 | 当前公开名 | 当前保真等级 | 建议 |
|---|---|---|---|---|
| 1 | rope_scaling 配置错误 | 当前目录无独立注册 | 未实现此入口 | 保持配置故障独立，不冒充运行时张量故障 |
| 2 | 持久权重重量化或参数扰动 | weight.requant_bias, weight.sign_corruption | mechanism_equivalent | 分别证明原存储、布局和派生副本；临时操作数替换应降为位置迁移 |
| 3 | SwiGLU/gate 数值精度分歧 | activation.swiglu_precision | same_object_relocated | 区分 gate 中间值与整个 SwiGLU 输出，不把缺 gate 的模型强配到普通激活 |
| 4 | 离线量化校准数据分布不匹配 | 当前目录无独立注册 | 未实现此入口 | 作为离线配置实验，不用运行时扰动代替校准问题 |
| 5 | 所需 RoPE 形态缺失 | 当前目录无独立注册 | 未实现此入口 | 记录能力缺失，不生成伪注入点 |
| 6 | cos/sin 读取错误行 | rope.position_clip | effect_proxy | 历史描述是 wrong_row；现 position_clip 只能标效果代理，不能说复现缓存不足 |
| 7 | MLP 部分 token 行贡献丢失 | mlp.contribution_loss, projection.input_attenuation | effect_proxy | 当前全输出置零和输入衰减分别标范围扩大、效果代理；不称 MoE 容量故障 |
| 8 | 有效激活行被 padding/零行替换 | 当前目录无独立注册 | 未实现此入口 | 按现场 mask 和执行路径适配，不能从模块行数推断 padding |
| 9 | 重量化饱和 | quant.saturation | mechanism_equivalent | 用真实除法、舍入和裁剪；输出增益只算代理 |
| 10 | 批共享 scale 导致分辨率拥挤 | quant.batch_scale_crowding, quant.scale_overestimate | effect_proxy, mechanism_equivalent | batch_scale 与单路 scale_over 分开，后者不证明批共享 |
| 11 | 激活重量化错误 | quant.activation_requant | mechanism_equivalent | 保留现数学；按实际量化结果证明消费 |
| 12 | 原始描述缺失，历史仅有 logits 错误/列替换线索 | lm_head.vocabulary_collapse | effect_proxy | 当前持久 LM-head 置零是效果代理；补原始对象前不得升格 |
| 13 | router 量化噪声改变路由 | 当前目录无独立注册 | 未实现此入口 | 分别核对分数、top-k 和真实路由；未实现不预填目标 |
| 14 | 旋转后 K cache 精度损失 | kv.key_quant.fp8_coarse.head_post, kv.key_quant.fp8_coarse.head_pre, kv.key_quant.fp8_coarse.token_post, kv.key_quant.fp8_coarse.token_pre, kv.key_quant.int4.head_post, kv.key_quant.int4.head_pre, kv.key_quant.int4.token_post, kv.key_quant.int4.token_pre | mechanism_equivalent | 前置 scale 来源与后置存储位置分开；递归状态不能冒充分页 KV |
| 15 | ND 别名写入丢失 | attention.alias_write_loss | mechanism_equivalent | 以真实 alias 关系确认，不按 ND 名字直接通过 |
| 16 | 卷积计算精度降低 | vision.compute_precision | same_object_relocated | 2D/3D、输入 cast 与计算精度分别标注；只改输出为代理 |
| 17 | 卷积空间 padding 错误 | vision.output_gain, vision.spatial_padding | effect_proxy, mechanism_equivalent | padding 与输出 gain 分别标机理候选/效果代理，不称 ConvTranspose 缺行 |
| 18 | API 数值缩放错误 | norm.output_gain | effect_proxy | 当前 norm gain 范围与历史单元素不同，按效果代理标注，不称 FP16 转换 |
| 19 | 矩阵乘累加精度或顺序错误 | lm_head.accumulation_precision | same_object_relocated | 当前分块参考实现须标范围/顺序差异，不能用有限输出变化证明硬件累加顺序 |
| 20 | 输入缓冲区错用；历史也列视觉操作数精度变体 | projection.input_buffer_swap, vision.compute_precision, vision.operand_quant | effect_proxy, same_object_relocated | 主输入替换不声称 kernel 越界；视觉变体保留独立对象和等级 |
| 21 | 权重 scale 持久损坏 | weight.scale_corruption | mechanism_equivalent | 与权重整数扰动分开记录布局和读取范围 |
| 22 | 位置编码读取错误行 | rope.position_row_swap | mechanism_equivalent | 要求真实 rotary 消费，不能只改未被使用的索引 |
| 23 | 矩阵乘内部溢出导致非有限输出 | projection.nonfinite | effect_proxy | 当前输出 Inf 为效果代理；不能宣称复现 baddbmm FP16 内部溢出 |
| 24 | 采样指数噪声偏差 | sampling.noise_bias | mechanism_equivalent | 温度为零应作为负例，不能用 greedy 无变化判定成功 |
| 25 | 独立 HCCL 故障工具的通信问题 | 当前目录无独立注册 | 未实现此入口 | 独立工具不等于当前模块已接入；不得借 row38 自动计入 |
| 26 | attention 输出写到错误目的区 | attention.destination_misdirect | same_object_relocated | 按有效行整块私有缓冲替换；保留未覆盖列，不声称 kernel 越界 |
| 27 | 与第15行相同的 ND alias 问题 | 当前目录无独立注册 | 未实现此入口 | 记为第15行历史关系，不能新增一次通过数 |
| 28 | attention softmax 分母重放错误 | attention.denominator_proxy | effect_proxy | 当前输出除以常数只算效果代理；内部 denominator_replay 另行实现 |
| 29 | 特定硬件条件下的缺陷 | 当前目录无独立注册 | 未实现此入口 | 硬件条件不满足则不适用，不用 A2 扰动冒充 |
| 30 | 归一化方差计算错误 | norm.variance_over, norm.variance_under | effect_proxy | 当前 norm 输出 gain 是方差偏差的效果代理，不称训练整数方差实现 |
| 31 | 重量化路径或 scale 传递错误 | quant.requant_path, quant.scale_transfer_corruption | mechanism_equivalent | scale_transfer 与 requant_output 分别记录时点，不能合称内部同一机理 |
| 32 | 卷积输入/计算精度错误 | vision.compute_precision, vision.input_quant | same_object_relocated | 输入量化与 compute_precision 保持独立变体元数据 |
| 33 | paged decode 累加故障 | 当前目录无独立注册 | 未实现此入口 | 历史 Source105 单点不能替代当前部署绑定；保留待适配 |
| 34 | 图融合相关错误的有限精度代理 | 当前目录无独立注册 | 未实现此入口 | 当前未单独注册；eager 精度扰动只是代理，不是融合根因 |
| 35 | 分母重放相关的错误输出 | 当前目录无独立注册 | 未实现此入口 | 与28行关联记录；累加顺序变化不等价于分母重放 |
| 36 | BIOS 配置问题 | 当前目录无独立注册 | 未实现此入口 | 不纳入运行时注入，不能随普通 inject 改 BIOS |
| 37 | 量化舍入偏差 | quant.rounding_bias | mechanism_equivalent | 固定输入和 scale 的局部 floor/trunc；记录实际数学 |
| 38 | TP 通信量化误差 | comm.allreduce_quant.entry, comm.allreduce_quant.native | same_object_relocated | 入口量化不声称修改传输协议；Native 也需按实际覆盖对象分级 |
| 39 | 矩阵乘累加范围异常 | matmul.accumulation_range | effect_proxy | 当前有限精度扰动标效果代理；本任务不修改第39行数学 |
| 40 | KV 更新写入错误槽位 | kv.misdirect.cross_block, kv.misdirect.in_block | mechanism_equivalent | 同块/跨块分别证明页所有权；未知生命周期不得试写 |
| 41 | 原始描述缺失；旧记录输入替换与后续 KV 尾部映射冲突 | kv.tail_corruption | effect_proxy | 保留原始身份待核实；当前 KV 尾部实现不能宣称原故障机理一致 |

## 第 1 行：rope_scaling 配置错误

对象：位置编码配置。时点：构造位置编码之前。
读取者和范围：使用该配置的全部位置编码请求。恢复：恢复配置并重建受影响实例，不能只撤 hook。

入口顺序：control（mechanism_equivalent）。
建议：保持配置故障独立，不冒充运行时张量故障。

## 第 2 行：持久权重重量化或参数扰动

对象：权重及其 scale 和派生副本。时点：真实参数读取之前。
读取者和范围：选定参数的全部真实读取者。恢复：排空读取，逐字节恢复原件及派生副本并审计。

入口顺序：parameter_storage（mechanism_equivalent） → component（mechanism_equivalent） → visible_operator（same_object_relocated）。
建议：分别证明原存储、布局和派生副本；临时操作数替换应降为位置迁移。

## 第 3 行：SwiGLU/gate 数值精度分歧

对象：门控分支中间值。时点：门控乘法之前；若改最终输出则声明时点迁移。
读取者和范围：实际门控分支的有效 token。恢复：移除改写并验证后续输出恢复。

入口顺序：visible_operator（mechanism_equivalent） → module_hook（same_object_relocated） → component（same_object_relocated）。
建议：区分 gate 中间值与整个 SwiGLU 输出，不把缺 gate 的模型强配到普通激活。

## 第 4 行：离线量化校准数据分布不匹配

对象：校准数据和生成的量化参数。时点：量化制品生成阶段。
读取者和范围：使用制品的全部推理请求。恢复：恢复原制品并重建缓存，保留新旧身份。

入口顺序：control（mechanism_equivalent）。
建议：作为离线配置实验，不用运行时扰动代替校准问题。

## 第 5 行：所需 RoPE 形态缺失

对象：位置编码能力。时点：模型准入阶段。
读取者和范围：需要此形态的模型。恢复：无写入；明确不适用。

入口顺序：control（mechanism_equivalent）。
建议：记录能力缺失，不生成伪注入点。

## 第 6 行：cos/sin 读取错误行

对象：旋转位置索引和对应 cos/sin 行。时点：旋转运算读取之前。
读取者和范围：选定 token 的真实旋转读者。恢复：撤销索引替换，恢复原表及输出。

入口顺序：visible_operator（mechanism_equivalent） → module_hook（same_object_relocated） → component（same_object_relocated）。
建议：历史描述是 wrong_row；现 position_clip 只能标效果代理，不能说复现缓存不足。

## 第 7 行：MLP 部分 token 行贡献丢失

对象：MLP 输出选定 token 行。时点：输出进入 residual 之前。
读取者和范围：原输出的实际下游读者；行集合需记录。恢复：撤改写，确认后续请求恢复。

入口顺序：module_hook（mechanism_equivalent） → visible_operator（mechanism_equivalent） → component（same_object_relocated）。
建议：当前全输出置零和输入衰减分别标范围扩大、效果代理；不称 MoE 容量故障。

## 第 8 行：有效激活行被 padding/零行替换

对象：有效行与 padding 的映射。时点：prepare/分发行映射后，消费者读取前。
读取者和范围：真实有效行；排除 padding，保持请求对齐。恢复：恢复行映射及缓冲区，清理跨 rank 状态。

入口顺序：component（mechanism_equivalent） → visible_operator（same_object_relocated） → control（effect_proxy）。
建议：按现场 mask 和执行路径适配，不能从模块行数推断 padding。

## 第 9 行：重量化饱和

对象：量化整数和配套 scale。时点：DQ 后、真实 QMM 读取前。
读取者和范围：同一生产者配对的 QMM。恢复：私有操作数撤销；原量化值和 scale 不被污染。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（effect_proxy）。
建议：用真实除法、舍入和裁剪；输出增益只算代理。

## 第 10 行：批共享 scale 导致分辨率拥挤

对象：同批请求的量化 scale。时点：同批量化和 QMM 之间。
读取者和范围：实际同批请求，必须有 batch 对齐证据。恢复：原 scale/量化值不变，清理批内关联。

入口顺序：component（mechanism_equivalent） → visible_operator（mechanism_equivalent） → module_hook（effect_proxy）。
建议：batch_scale 与单路 scale_over 分开，后者不证明批共享。

## 第 11 行：激活重量化错误

对象：激活量化整数及 scale。时点：量化结果交付消费者前。
读取者和范围：真实 QMM 的配对输入。恢复：私有替换撤销，原激活和 scale 保持不变。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（effect_proxy）。
建议：保留现数学；按实际量化结果证明消费。

## 第 12 行：原始描述缺失，历史仅有 logits 错误/列替换线索

对象：待核实的词表输出列。时点：输出列形成或读取时；原时点未知。
读取者和范围：指定词表列和实际所有者 rank。恢复：恢复存储、词表分片身份和输出。

入口顺序：runner（effect_proxy） → parameter_storage（effect_proxy） → visible_operator（effect_proxy）。
建议：当前持久 LM-head 置零是效果代理；补原始对象前不得升格。

## 第 13 行：router 量化噪声改变路由

对象：router logits/概率/top-k 输入。时点：专家选择之前。
读取者和范围：实际专家选择和 dispatch；仅噪声不等于换专家。恢复：撤噪声并清空请求关联，不污染 router 参数。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（same_object_relocated）。
建议：分别核对分数、top-k 和真实路由；未实现不预填目标。

## 第 14 行：旋转后 K cache 精度损失

对象：新写入 K 槽位和 scale。时点：位置变换后写入、后续 attention 读取前。
读取者和范围：所属请求、页和 KV head 的全部读者。恢复：页释放前恢复字节，租约归零；重建必须按已有协议证明。

入口顺序：component（mechanism_equivalent） → visible_operator（same_object_relocated） → native（same_object_relocated）。
建议：前置 scale 来源与后置存储位置分开；递归状态不能冒充分页 KV。

## 第 15 行：ND 别名写入丢失

对象：共享存储的别名与私有副本。时点：写者和预期读者之间。
读取者和范围：实际共享 base 的读写关系。恢复：恢复别名/写入目标和存储，不留下私有副本租约。

入口顺序：component（mechanism_equivalent） → visible_operator（mechanism_equivalent） → module_hook（effect_proxy）。
建议：以真实 alias 关系确认，不按 ND 名字直接通过。

## 第 16 行：卷积计算精度降低

对象：卷积输入、权重和计算精度。时点：卷积内部乘加之前。
读取者和范围：真实卷积读者及其输出。恢复：原权重输入不变，恢复计算入口。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（same_object_relocated）。
建议：2D/3D、输入 cast 与计算精度分别标注；只改输出为代理。

## 第 17 行：卷积空间 padding 错误

对象：卷积输入的空间边界。时点：卷积读取前。
读取者和范围：实际卷积窗口，不改变无关通道/时间维。恢复：恢复入口和原输入，输出后续恢复。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（same_object_relocated）。
建议：padding 与输出 gain 分别标机理候选/效果代理，不称 ConvTranspose 缺行。

## 第 18 行：API 数值缩放错误

对象：实际 API 返回值。时点：返回后下游读取前。
读取者和范围：被缩放元素/行的实际读者。恢复：撤销返回值替换，确认输出恢复。

入口顺序：module_hook（mechanism_equivalent） → visible_operator（mechanism_equivalent） → component（same_object_relocated）。
建议：当前 norm gain 范围与历史单元素不同，按效果代理标注，不称 FP16 转换。

## 第 19 行：矩阵乘累加精度或顺序错误

对象：累加中间值。时点：矩阵乘内部累加阶段。
读取者和范围：全部被改变的累加路径。恢复：撤内部改写，原操作数不变。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → visible_operator（same_object_relocated） → module_hook（effect_proxy）。
建议：当前分块参考实现须标范围/顺序差异，不能用有限输出变化证明硬件累加顺序。

## 第 20 行：输入缓冲区错用；历史也列视觉操作数精度变体

对象：算子实际输入存储。时点：真实算子读取之前。
读取者和范围：选定实际读者，区分错址与精度变体。恢复：读完恢复原输入字节，所有 lease 清零。

入口顺序：visible_operator（mechanism_equivalent） → native（same_object_relocated） → component（same_object_relocated） → module_hook（effect_proxy）。
建议：主输入替换不声称 kernel 越界；视觉变体保留独立对象和等级。

## 第 21 行：权重 scale 持久损坏

对象：权重 scale 及派生表示。时点：权重读取之前。
读取者和范围：选定参数所有读取者。恢复：排空、逐字节恢复和派生副本审计。

入口顺序：parameter_storage（mechanism_equivalent） → component（mechanism_equivalent） → visible_operator（same_object_relocated）。
建议：与权重整数扰动分开记录布局和读取范围。

## 第 22 行：位置编码读取错误行

对象：位置索引/cos-sin 行。时点：旋转读取前。
读取者和范围：对应 token 的真实旋转算子。恢复：恢复表和入口，后续请求逐位恢复。

入口顺序：visible_operator（mechanism_equivalent） → module_hook（same_object_relocated） → component（same_object_relocated）。
建议：要求真实 rotary 消费，不能只改未被使用的索引。

## 第 23 行：矩阵乘内部溢出导致非有限输出

对象：内部累加值及输出。时点：原故障在矩阵乘内部。
读取者和范围：对应输出及下游读者。恢复：原参数不变，撤故障后输出恢复。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → visible_operator（effect_proxy） → module_hook（effect_proxy）。
建议：当前输出 Inf 为效果代理；不能宣称复现 baddbmm FP16 内部溢出。

## 第 24 行：采样指数噪声偏差

对象：随机采样中的噪声。时点：概率与噪声组合、选 token 之前。
读取者和范围：非贪心采样请求；固定 RNG 对照。恢复：恢复采样入口，业务随机状态按契约保持。

入口顺序：runner（mechanism_equivalent） → visible_operator（mechanism_equivalent） → component（same_object_relocated）。
建议：温度为零应作为负例，不能用 greedy 无变化判定成功。

## 第 25 行：独立 HCCL 故障工具的通信问题

对象：集合通信缓冲和通信组。时点：真实 collective 执行时。
读取者和范围：实际成员组全部 rank。恢复：恢复缓冲、通信组同步和健康。

入口顺序：native（mechanism_equivalent） → visible_operator（same_object_relocated） → control（effect_proxy）。
建议：独立工具不等于当前模块已接入；不得借 row38 自动计入。

## 第 26 行：attention 输出写到错误目的区

对象：FIA 输出与实际 residual 目的区。时点：residual 消费前。
读取者和范围：同层全部有效 token；匹配列范围的真实读者。恢复：消费后逐字节恢复 residual，lease 和 native 区归零。

入口顺序：visible_operator（mechanism_equivalent） → native（same_object_relocated） → component（same_object_relocated）。
建议：按有效行整块私有缓冲替换；保留未覆盖列，不声称 kernel 越界。

## 第 27 行：与第15行相同的 ND alias 问题

对象：共享 base 的别名关系。时点：写者与读者之间。
读取者和范围：实际 alias 关系。恢复：原存储与写入目标恢复。

入口顺序：component（mechanism_equivalent） → visible_operator（mechanism_equivalent） → module_hook（effect_proxy）。
建议：记为第15行历史关系，不能新增一次通过数。

## 第 28 行：attention softmax 分母重放错误

对象：内部归一化分母状态。时点：attention 内部归一化时。
读取者和范围：同一 query 的注意力归一化读者。恢复：恢复内部状态/入口，不污染 KV。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → visible_operator（effect_proxy） → module_hook（effect_proxy）。
建议：当前输出除以常数只算效果代理；内部 denominator_replay 另行实现。

## 第 29 行：特定硬件条件下的缺陷

对象：特定硬件的算子状态。时点：原硬件触发条件满足时。
读取者和范围：原硬件/算子范围。恢复：按原故障恢复协议；当前未有完整条件。

入口顺序：control（effect_proxy）。
建议：硬件条件不满足则不适用，不用 A2 扰动冒充。

## 第 30 行：归一化方差计算错误

对象：方差或归一化分母。时点：归一化内部除法之前。
读取者和范围：真实 norm 读者。恢复：恢复状态/入口，原参数不变。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（effect_proxy）。
建议：当前 norm 输出 gain 是方差偏差的效果代理，不称训练整数方差实现。

## 第 31 行：重量化路径或 scale 传递错误

对象：量化输出或配套 scale。时点：生产者到真实消费者之间。
读取者和范围：同一量化链的实际读者。恢复：撤私有替换，原值与关联记录归零。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（effect_proxy）。
建议：scale_transfer 与 requant_output 分别记录时点，不能合称内部同一机理。

## 第 32 行：卷积输入/计算精度错误

对象：卷积输入与计算操作数。时点：卷积读取或计算阶段。
读取者和范围：实际卷积读者。恢复：原输入权重不变，入口恢复。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（same_object_relocated）。
建议：输入量化与 compute_precision 保持独立变体元数据。

## 第 33 行：paged decode 累加故障

对象：paged attention 累加路径。时点：decode 实际累加阶段。
读取者和范围：真实页表和有效 token。恢复：恢复累加入口、页生命周期与资源。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → visible_operator（same_object_relocated）。
建议：历史 Source105 单点不能替代当前部署绑定；保留待适配。

## 第 34 行：图融合相关错误的有限精度代理

对象：原图融合的计算语义。时点：融合计算阶段。
读取者和范围：原融合读者及其结果。恢复：恢复图/算子入口和状态。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → module_hook（effect_proxy）。
建议：当前未单独注册；eager 精度扰动只是代理，不是融合根因。

## 第 35 行：分母重放相关的错误输出

对象：内部 attention 分母状态。时点：attention 归一化阶段。
读取者和范围：同 query 的归一化读者。恢复：恢复分母状态并证明后续结果。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → module_hook（effect_proxy）。
建议：与28行关联记录；累加顺序变化不等价于分母重放。

## 第 36 行：BIOS 配置问题

对象：系统硬件配置。时点：启动和部署阶段。
读取者和范围：整机及相关服务。恢复：恢复已记录配置，按系统维护流程验证。

入口顺序：control（mechanism_equivalent）。
建议：不纳入运行时注入，不能随普通 inject 改 BIOS。

## 第 37 行：量化舍入偏差

对象：量化整数的舍入结果。时点：量化结果被 QMM 读取前。
读取者和范围：同一输入及 scale 对应的真实读者。恢复：私有结果撤销，不修改全局 round。

入口顺序：visible_operator（mechanism_equivalent） → component（mechanism_equivalent） → module_hook（effect_proxy）。
建议：固定输入和 scale 的局部 floor/trunc；记录实际数学。

## 第 38 行：TP 通信量化误差

对象：真实 collective 缓冲区。时点：collective 输入或传输处理阶段。
读取者和范围：真实成员组和所有参与 rank。恢复：缓冲字节/原入口恢复，通信资源归零。

入口顺序：visible_operator（same_object_relocated） → native（mechanism_equivalent） → component（same_object_relocated）。
建议：入口量化不声称修改传输协议；Native 也需按实际覆盖对象分级。

## 第 39 行：矩阵乘累加范围异常

对象：内部累加范围。时点：内部乘加阶段。
读取者和范围：实际累加读者和输出。恢复：撤故障，原权重/输入不变。

入口顺序：component（mechanism_equivalent） → native（mechanism_equivalent） → visible_operator（effect_proxy） → module_hook（effect_proxy）。
建议：当前有限精度扰动标效果代理；本任务不修改第39行数学。

## 第 40 行：KV 更新写入错误槽位

对象：请求所属 K cache 槽位。时点：写入后、后续 token 读取前。
读取者和范围：本请求与受误写目标的真实读者。恢复：恢复所有被改槽位，页释放前归还租约。

入口顺序：component（mechanism_equivalent） → visible_operator（same_object_relocated） → native（same_object_relocated）。
建议：同块/跨块分别证明页所有权；未知生命周期不得试写。

## 第 41 行：原始描述缺失；旧记录输入替换与后续 KV 尾部映射冲突

对象：待核实；当前实现为 K cache 尾部。时点：当前为 KV 写入/读取之间；历史时点未知。
读取者和范围：当前 KV 槽位的实际读者。恢复：恢复槽位字节、页租约和 native 区。

入口顺序：native（effect_proxy） → component（effect_proxy） → visible_operator（effect_proxy）。
建议：保留原始身份待核实；当前 KV 尾部实现不能宣称原故障机理一致。
