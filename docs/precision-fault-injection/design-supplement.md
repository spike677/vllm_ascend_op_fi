# 精度故障注入设计说明书补充

适用版本：B.3 rc1，2026-12-06。产品发行提交54c8512545b602322204b4bf88ada03124653781，源码cf6dc0ace9641661fad41982645acf390dadb2ca。本文给出6.2节的合入目标与替换范围，补齐12类缺口；未直接修改原系统设计说明书。6.2.1—6.2.12为本补充建议的子节编排，黄区合入时对照原目录保留其他已存在内容并统一编号。

证据基准是冻结产品源码、[测试报告](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)、65项日常结果索引和d43b1937配置实验。后续开发线能力不自动计入rc1。本文只读既有证据，没有新启动服务或设备实验。正式资格L3未完成；日常实测、方法说明、未实现和不适用分开记录。

## 6.2.1 模式目录与五层映射〔替换概数，新增逐项目录〕

以65个公开名为用户目录：45个库能力公开名与20个通用名。内部有47个库配方加20个通用配方；三个视觉计算精度配方合并为一个公开名，因此不能把内部67项当作公开命令数。名字与库行不是一一对应；旧公共编号、库行号、B.2旧名也不是同一套编号。

五层用于描述首个受控边界，而不是宣称五层都实现了注入。用户模型层覆盖存活权重及语义模块；应用使能层负责运行配置与模型制品选择；AI框架层负责调度、hook、张量和缓存；CANN层指向真实算子操作数或Native区域；硬件层仅列BIOS方法和特定硬件不适用项。Python改写CANN操作数不等于修改CANN内核。

逐个公开名的层次、对象、原语、scope、配置和状态见本文附录A；中文作用见使用说明第4章，B.2旧名对照见集成说明第5章。catalogue-65.json提供完整配方、内部名及SHA，作为机器可核对目录。通用原语仍受目标布局与归属限制。

|配置模式|层次与对象|原语和范围|支持状态|
|---|---|---|---|
|推理库行1|应用使能；text_config.rope_parameters|启动覆盖YaRN factor=4、原窗口4096；整个新实例|日常实测：4/16回答变化，原配置重启16条恢复|
|推理库行8|AI框架；PCP/DCP并行配置|PCP=2或DCP=2，TP2/KV heads4；启动阶段|日常实测：两者启动失败；无运行时写入|
|推理库行4|应用使能；量化校准数据和制品|失配校准集重新量化；独立模型副本|仅方法说明，未实测|
|推理库行36|硬件；BIOS设置|按厂商规则变更专用机配置并重启|仅方法说明，未实测|
|训练seed|应用使能；数据缓存身份|改变seed并生成对应缓存；训练数据顺序|shuffle函数级实测；完整训练未测，见6.2.8|
|训练shuffle|AI框架；样本shuffle index|独立cache内改为恒等索引；不取消文档级打乱|仅方法说明|
|训练拓扑|AI框架；TP/PP/CP及推导DP|构造不合法分组；进程组初始化|参数校验级实测；未运行实际进程组，见6.2.8|
|训练heads/groups/层数|用户模型；结构分片|构造违反具体布局约束的配置|参数校验实测；groups前向异常引用公开证据，见6.2.8|
|训练GBS/MBS|应用使能；梯度累计|改变整除关系并核对实际GBS|参数校验与批量计算器实测，见6.2.8|
|训练序列位置|用户模型；位置编码|缩小位置上限；结果取决于编码与版本|参数校验级实测，见6.2.8|
|训练学习率/优化器|应用使能；更新规则|配对改变lr/min-lr或独立优化器参数|仅方法说明|
|训练内存/设备/路径|AI框架；启动资源|专用环境构造非法映射或过大负载|仅方法说明|
|训练checkpoint|应用使能；恢复状态|副本缺分片或拓扑/优化器/RNG不匹配|仅方法说明|

41行中不作为本轮独立运行时用例执行的行：1/8为另行配置实测；4/36只给方法；5是GPT-NeoX RoPE能力缺失、不是Qwen3.8数值注入；13需要MoE/V4；25独立HCCL工具未纳入rc1公开目录；27历史ND/alias归属不自动成为新的rc1独立用例，不能用15截图直接登记27；29依赖310P硬件；33既有Source105历史单点证据没有形成本rc1公开配方及完整产品链；34历史命名代理没有纳入本rc1目录。33/34本组合暂缓，不能记作功能不存在或永久不适用。28已有输出衰减代理日常检查，但不在33项截图代表清单中，真实denominator replay仍未实现。

## 6.2.2 公开注册与固定契约〔替换泛化fault_spec〕

用户入口只接收注册的公开名和五个控制命令，不允许用户传入任意张量地址、Python代码或Native库。公开名精确映射到固定内部配方；B.2名称为迁移对照，不是自动别名。inspect展示实际选点；未找到目标、部署不支持或源文件身份不符时拒绝。

配方摘要为SHA256(json.dumps(body, sort_keys=True))，body包含内部name、revision=4以及目录中全部字段。通用配方另含自身revision=1的摘要；改变参数或作用域就改变配方身份，不能复用旧资格。源码依据：[公开名表](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/dcatpfi_tools/b3_public_names.py)、[配方与语义选点](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/recipes.py)、[控制契约](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/control_contract.py)。

|控制字段|类型/约束|检查失败|
|---|---|---|
|call_id|32位小写十六进制字符串|B3_CONTROL_CALL_ID|
|mode|必须等于当前runtime.mode|B3_CONTROL_MODE_OR_RECIPE_CHANGED|
|recipe_sha256|必须等于本次固定配方摘要|同上|
|members|必须与实际组成员有序列表一致|B3_CONTROL_GROUP_CHANGED|
|boot_ids|键集合必须覆盖全部成员；本rank值等于存活Worker身份|B3_WORKER_BOOT_CHANGED_REBOOTSTRAP_REQUIRED|

字段集合恰为上述五项，缺失或多余均B3_CONTROL_CONTRACT_FIELDS。该contract嵌入内部控制调用，owner/generation另由会话传入；它不是向用户开放的fault_spec。尚不存在通用position/params任意组合接口。

固定参数例：row2 int8权重+96并饱和；row3有限浮点尾数保留0位；row12指定token IDs=[10,11,12]；row14整数限幅7、浮点有限格点上界448，scale=amax/limit/16，pre/post与token/head由名称选择；norm gain=256、variance_under输出×8、variance_over输出×0.125；row28输出÷64。通用原语seed=42，basis_points=100，稀疏数量权重4、其余1；不是所有原语都只改这些稀疏元素。完整固定参数由配方及处理函数共同定义，不能只看配方JSON就假设不存在硬编码参数。依据：[固定变换](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/primitives.py)、[通用原语](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/generic.py)、[处理函数分派](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/runtime.py)。

返回码：0为控制完成，4为契约拒绝，5为内部错误或恢复未证实。所有rank证明未写入且服务健康时，可回报“未改动状态，服务可继续”；部分写入、未知状态或恢复失败不得降成4。名称错配、owner冲突、boot变化、Native SHA不符及布局不符各保留结构化原因。rc2的layer/count/seed参数开放仅设计，本文不增加新用户参数。

## 6.2.3 注入对象与消费边界〔新增〕

Module前置边界修改真实输入或返回私有替代；后置边界修改已计算结果。TorchDispatchMode在实际算子调用前后关联张量。元数据分配不算数值消费，clone/copy/aten::to等先传播别名链，最终数值算子成功返回才计消费。指针、存储偏移、形状、dtype和生命周期都参与身份判断；“某个hook被调用”不能单独证明实际消费者读取了修改。依据：[dispatch与消费跟踪](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/runtime.py)、[复制与别名关联](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/consumer_aliases.py)。

row15是全注意力后端真实输出缓冲区的写入丢失；模型输出相似不替代别名链证明。FIA只在可见真实算子和同层同一步元数据上接线；GDN/Triton融合路径不能因为模块名称相近就算FIA命中。未暴露的内部边界不通过重放算子伪造读取。图模式未验证；不能外推eager hook结论。

Native沿用既有区域ABI，先验证库的绝对路径和SHA，再绑定存活Tensor区域及owner/generation；acquire、copy/apply、consumed、restore由真实消费者包围。每区域≤1MiB，最多256 lease，候选总预算64MiB。目标/源连续、BF16、相同形状且不共用存储；用户不可指定任意地址。源码：[Native桥接](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/native.py)。

row26读取同层同一步FIA [T,3072]，写到residual[:T] [T,5120]前3072列，后2048列保留；不是把整个5120维目标替换成宽度不足的FIA。row20替换QMM实际输入，row41改真实Value缓存所选行各head最后32列并在消费后恢复。三者共用Native库不代表区域语义相同。

KV只处理本请求新分配且已证明归属的槽，记录请求代际、块组、slot、dtype/layout和存储身份。后续合法writer取代旧写入时释放旧租约，不强写旧快照覆盖新内容；实际free barrier完成恢复和证明，再准许clean。row40同块/跨块错写仍只能使用受控槽，不能任意改历史KV。源码：[槽位账本](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/storage.py)、[KV错位](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/kv_misdirect.py)。

视觉须定位真实视觉塔Conv3d及forward_oot对象；文本实例的同名类模板不能代表视觉实例。视觉计算精度、空间padding、操作数量化与输入量化分别有自己的真实边界；每次图片请求清encoder cache以避免复用绕过目标。row28只把attention后端输出缩小，属于效果代理；row39限制局部QMM累加范围并替换结果，属于现象代理，均不宣称原硬件缺陷或原始归约机制被重建。

## 6.2.4 多rank与会话〔替换all-ranks简写〕

实际TP组来自运行上下文，不按“TP2就一定是rank0/1”在新环境推断。rc1证据为TP2；TP4仅CPU模型和TP2回归，不声称TP4实机。PP/DP/EP及MoE未验证。复制、行列切分候选可提示未验证环境，词表、KV、通信、批内共享需要更严格归属约束。依据：[实际组上下文](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/group.py)。

owner是会话持有者，generation严格递增；clean必须同时匹配owner/generation，且无模型步骤在途。Native lease、KV请求代际、method pin和快照分别归属真实活对象。单rank拒绝不能记为整组成功；先汇总所有rank状态，对已写入rank执行产品恢复，最严重结果决定整组是否隔离。不得接管另一个owner的binding，不重放失败collective。

row26允许故障阶段两rank本地输入数值不同，但clean后必须恢复原始本地字节和后续公共输出一致性。c22完整回归16条请求两rank各16层applied=consumed=1536、failed=0；无HCCL错误，clean后完整logits恢复且同请求跨rank哈希一致，native_regions归零。这个结论来自专门完整logits回归，不是33项截图里的回答比较。依据：[c22第26行恢复结果](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/docs/b3-design-20261205/c22-results.md)。

Worker重启使boot_id失效，必须重新bootstrap/核对部署身份；不能拼接两个进程的证据。同一实例一次只开启一个配方，重复inject应拒绝；拒绝后服务可否继续以写入与恢复状态为准。

## 6.2.5 生命周期与失败恢复〔替换通用reload描述〕

配置安装与bootstrap → inspect/list/show → 基线 → inject → 业务推理/query → clean → 恢复推理/audit。configure指部署初始化，不是本版本新增的dcat命令。日常控制和测量分开，完整logits恢复由独立测量验证，不能把无错误clean等同测量通过。

权重只在开启时快照并改写，快照上限1GiB/rank；KV预算也为1GiB/rank但只保存受控新槽，随请求释放。它不是每个对象都可单独分配1GiB，也不是宿主/服务总内存上限。帧证据日常保留256、验收8192；截断必须在审查中说明。Native另受64MiB和lease预算约束。

clean先确认owner/generation、无在途步骤、KV租约已释放、Native区域数零、HCCL状态与缓冲区零、method pin仍属于当前包装；再恢复快照、卸载hook/pin、清会话资源。顶层audit是清理后状态；clean.final中的audit可能是清理前快照，不可混用。常驻dispatcher安装数不要求零，活跃hook/租约/Native等必须零。源码：[clean与audit实现](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/runtime.py)。

|失败状态|处理与继续条件|不能声称|
|---|---|---|
|写前结构化拒绝|证明所有rank未写入；仅恢复本控制器暂停；健康后允许业务|不能把未知状态写成未改动|
|写后可恢复|真实消费边界返回合法值，走现有标准恢复；字节、租约、审计与新请求均通过才继续|不能按错误字符串预判一定能恢复|
|恢复不明、OOM、Worker退出或collective卡死|recovery_required/隔离；停止业务，保留原件，按提示clean；不能完成时重启专用实例|重启不能算本次clean通过|

rc1并不承诺任意模型步骤异常都能软恢复。能返回合法原值的前置边界、已计算结果的后置边界可以记录失败并继续到控制边界；不能返回合法值的路径可能使引擎退出。不得为了继续运行重算算子、强写失效快照或误恢复其他控制器的暂停。超时保留首次失败与rank状态，只处理本任务进程。

## 6.2.6 基线管理〔新增〕

基线绑定模型和tokenizer制品、镜像/框架/Native字节、配方、启动参数、TP组和Worker身份，以及prompt、图片和请求SHA。修改任何决定数值路径的内容后重新判断基线适用性。基线由测试执行方在未注入且审计清洁时生成，保留到该版本审查结束；不自动覆盖原件。

普通截图请求seed42、temperature0；采样噪声用包内固定非零温度以走真实采样路径。每阶段先4 token后8 token；B8每次请求包含8题；视觉每次POST前清encoder cache。8K使用跨4096位置长prompt。先核对重复基线稳定，不能将随机波动归因到注入；截图原件只证明已执行的基线/恢复对照，没有额外执行置信区间研究。

完整logits逐位恢复需同输入前缀、位置、dtype、shape、rank的原件hash/字节相等；回答相等或top-k相等都不足以证明。独立测量启用时记录其开销，不与采集关闭的吞吐混算。基线缺失时只能说明控制执行与命中，不能给数值偏离结论。

## 6.2.7 指标与判定〔替换指标名列表〕

回答变化：按choice index对齐，比较text或视觉message.content；有token_ids才加token-ID比较。finish_reason=length只说明长度截断，不能单凭短输出认定错误。有限回答变化可能只是措辞变化；语义退化须按题目答案另行人工判定。非有限效果要求与故障归因关联的NaN/Inf证据或产品NONFINITE_RESULT，普通HTTP错误不算。

applied为站点实际应用计数，consumed为已识别真实数值消费者读取并返回的计数，failed为失败计数；requests是请求数，frames是调度步数，不能互换。各rank独立记录，不通过跨rank求和掩盖某rank失败。日常汇总不等于逐请求逐元素正式证明。

row14/40截图每rank16站点，4+8共12步，applied=192；缓存消费为16×[(4−1)+(8−1)]=160。首步PrefillNoCache读取当前K/V而非缓存，后续DecodeOnly读取缓存。消费计数按匹配缓存指针的真实attention调用，不按改写slot数量。这一解释由源码与计数算式支持；日常原件未逐帧保存所有attention_state，不能写成逐slot完整追踪证明。row40恢复证明总384、保留256、丢弃128，不能倒推被丢弃部分的每个事件。两rankclean审计归零及4/8恢复响应另有独立原件支撑。详见测试报告“第14/40行计数说明”。

|判定项|公式或条件|本次范围|
|---|---|---|
|回答变化率|变化choice数 / 有效choice数，4/8分别统计|33代表项已记录，不等于错误率|
|完整logits恢复|全部位置原件字节或SHA逐位相同|有专门回归证据；截图66组只比响应|
|ΔNLL/PPL|NLL=−Σlog p(target)/N；Δ=fault−base；PPL=exp(NLL)，比值=exp(Δ)|旧4题测量另有原件；本轮33截图未测|
|KL/MSE/熵|需共同支持集、位置、精度与聚合定义|未实现，不填虚构结果|
|触发判定|真实修改+真实消费+效果+恢复证据|无效果、无消费或恢复不明分别记录，不合并成通过|

CATEye自动关联、总体误报率/漏报率及统计置信区间未实现或未研究。守卫拒绝是有效负例结果，不是故障效果成功。

## 6.2.8 训练配置故障方法

复制官方脚本，每次只改一项，日志和--data-cache-path使用独立目录，不写checkpoint；恢复时用原脚本重新运行。

|序号|故障|构造方法|效果|怎么看|
|---|---|---|---|---|
|1|TP和注意力头数不整除|Qwen3-8B（32头）用3卡，TP=3|启动参数校验失败：num_attention_heads (32) must be a multiple of tensor_model_parallel_size (3)|启动日志报错|
|2|卡数和并行规模不整除|4卡，TP=1、PP=3|启动参数校验失败：world size (4) is not divisible by total_model_size|启动日志报错|
|3|层数和PP不整除|num_layers=5、PP=2，使用均匀切分|启动参数校验失败：Number of layers should be divisible by the pipeline-model-parallel size；合法的num_layer_list非均匀切分不受此均分条件限制|启动日志报错|
|4|GBS和MBS×DP不整除|GBS=63、MBS=1、DP=2；分别不加和加--decrease-batch-size-if-needed|不加开关时参数校验失败；加开关时通过，实际GBS调整为62，改变训练批量。日志原文见表后|报错，或日志里的实际GBS|
|5|序列长度超过位置上限|seq_length=4096、max_position_embeddings=2048|启动参数校验失败；当前版本用RoPE也报错：max_position_embeddings (2048) must be greater than or equal to seq_length (4096)|启动日志报错|
|6|query groups和头数不匹配|32头，num_query_groups=12、TP=1|能通过参数校验；同类不整除配置在首次前向的注意力层出现shape错误（公开issue依据）。本版本只要求groups % TP == 0，TP大于groups时会被拒绝|首次前向报错位置：attention.py的mixed_qkv.view(...)|
|7|并行切分合法但改变了|4卡，TP1 PP2 DP2改为TP2 PP2 DP1|两种配置都通过参数校验；切分方式改变，训练时观察数值和速度是否偏离基线|对比loss、grad_norm、step时间|
|8|学习率异常|--lr和--min-lr同时放大10倍：1.25e-6→1.25e-5，1.25e-7→1.25e-6|可能出现loss和grad_norm偏离，严重时NaN或震荡|每步learning rate、loss、grad_norm|
|9|数据顺序改变|改--seed生成新shuffle缓存；或在独立缓存目录将shuffle_index.npy改为保持格式与有效索引的顺序排列。GPT预训练的--no-shuffle不控制这条shuffle构建路径|样本顺序改变，观察前几步loss差异|shuffle_index.npy的SHA、前若干样本ID、第一步loss|
|10|环境和checkpoint配置错误|设备不可见、MASTER端口冲突、HCCL超时过小；checkpoint路径不存在或分片与当前拓扑不一致|启动失败或运行异常，如HCCL超时、rank退出、加载失败|退出码和各rank报错|

第4条日志原文（保留原拼写）：

```text
decreasing batch size from 63 to 62to keep divisiblity by micro_batch_size=1 * data_parallel_size=2
```

依据与适用版本：MindSpeed-LLM 95cebe91、torch 2.1.0、CANN 9.3.0-rt。第1–5、7条做过参数校验级实测，不表示完成训练；第6条为参数校验实测加[Megatron-LM issue #5755](https://github.com/NVIDIA/Megatron-LM/issues/5755)的首次前向错误证据，本环境未实跑前向；第8–10条为方法，未实测，其中第9条“改seed会改变shuffle”已做函数级实测。较新的上游版本中，第5条仅对learned_absolute检查位置上限，第6条会在参数校验时直接拒绝头数与groups不整除。

## 6.2.9 量化、CANN与融合算子〔新增〕

真实W8A8链是模块输入 → DynamicQuant生成(q, pertoken_scale) → QMM读取同一对操作数 → 下游消费。关联包含对象/存储与布局；若真实pair不能证明，记录失败并用原算子路径，不把任意同形状张量当scale。per-token、per-channel权重scale和KV token/head尺度不可混写。源码：[DynamicQuant/QMM关联](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/fault_injection/b3/quant.py)。

|库行|实际环节与固定变化|性质|
|---|---|---|
|9|真实token scale缩小256倍，round后clamp到int8|饱和量化|
|10 Batch|实际批内共享amax/7，编码到−7…7；B1跳过并计数|真实合批尺度挤压，不以8个串行请求代替|
|10 scale_over|QMM pertoken_scale×64|消费者尺度放大|
|11|真实源值×256/scale再round、clamp|激活重量化|
|21|存活权重量化scale改写，实际QMM消费|权重持久区，不是token scale|
|31 transfer|QMM pertoken_scale÷256|尺度传递错误|
|31 requant|QMM结果按缩小尺度重量化|结果路径代理，非隐藏内核重写|
|37|scale×64后floor，再clamp|命名舍入偏置；不是所有硬件舍入模式切换|
|39|末行只保留max(1,K//64)段的局部累加并替换结果|累加范围代理，不等于硬件溢出|

round、clamp、dequant顺序会影响结果；不能用同名int8/FP8替代完整规则。row14 FP8采用有限E4M3格点后粗化，名称fp8_coarse明确这一点；pre尺度饱和允许误差超过一步，但仍需与该配方参考逐元素一致。更换CANN/torch_npu算子schema、dtype/layout/stride或函数来源后需重新适配审查。

## 6.2.10 环境、资源与性能〔新增〕

实测环境与使用说明第2章一致：A2 910B4双卡、Qwen3.8 W8A8、TP2/eager，CANN9.1.0，vLLM0.26.0和vLLM-Ascend0.26.0rc1。Python3.12.13，torch2.10.0+cpu、torch_npu2.10.0.post4。驱动25.5.0.b060、固件7.8.0.5.201。其他模型/设备、MindIE及图模式没有由本报告授予兼容结论。

|日常案例|inject秒|clean秒|基线/故障token每秒|证据口径|
|---|---|---|---|---|
|row3|0.308|0.309|3.677 / 2.017|c21日常表，按字节证明迁入rc1|
|row7 MLP|0.304|0.307|3.741 / 2.133|同上|
|row2 requant|2.006|0.975|3.653 / 2.203|持久权重；不是所有项都约0.3秒|
|row14 token_post|0.639|0.690|3.700 / 1.985|KV边界与恢复成本|
|row26|0.311|0.320|未在该日常摘要单列|c22真实新测，采集关闭|

来源：[日常任务结果表](https://github.com/spike677/vllm_ascend_op_fi/blob/54c8512545b602322204b4bf88ada03124653781/docs/b3-design-20261205/b3-tasks.md)及c22-results。表中的旧组合配置状态可能早于后续KIT，最终适用性以65项索引为准。上述约0.3秒只描述部分日常控制操作，不包含模型启动，不是性能SLA；完整logits采集开启的速率和截图工具内层elapsed不能直接与它相除。TTFT、并发吞吐、长期内存增长未在33截图中系统测量。

row26 BF16×5120源/目标预算推得最大3276有效行，3277写前拒绝；CPU覆盖上界及整块恢复，A2只证明所列请求，不声称3276行已A2实测。实际已有lease/字节也占预算。长prompt 8K是服务容量，不等于每个Native机制都支持所有8K有效行。

## 6.2.11 安全、证据与现场约束〔新增〕

模型及已发布制品只读，不改原权重文件；实验副本与证据放部署者指定目录。控制API限定回环并由本地可信宿主使用，开发模式和序列化开关按已验证启动记录启用，不应暴露到不可信网络；本版本不声称提供多租户鉴权隔离。

保留请求/响应、rank身份、配方与安装SHA、控制stdout/stderr、退出码、清理审计、截图及原件清单；逐文件SHA再绑定归档SHA。公开文档用占位符替代内部地址、端口、主机名、路径和工号。已发布原件保持原字节，新公开数据须另行授权和脱敏审查。证据目录可含prompt，不应宣称日志天然无敏感数据。

窗口有界且关闭时撤销本窗口设备隔离；只释放本任务资源，不动其他控制器或工作负载。失败原件保留，不为腾空间自行删除；长期留存/删除由负责人制定。用户可按明确的release脚本结束现场窗口，但重启/强停只算处置，不算恢复成功。本次文档工作未启动窗口。

## 6.2.12 测试、验收与引用〔新增〕

CPU验证数学变换、布局/边界、owner/代际、缺rank/单rank拒绝、恢复失败、名称/参数/Native身份负例；无设备安装核对独立包导入；A2核对真实消费者、标准恢复与后续请求；黄区迁移需自己的安装身份和现场回执。不同层验证不能互相替代。

33截图代表项=29库行+4通用原语。28项出现有限回答变化，5项为非有限效果；66组4/8规范化响应恢复检查通过，控制调用exit0、两rank清理审计归零。B8每阶段两次8题批量请求；非有限HTTP响应保留原件。截图数量和单元格映射见报告，流程图仅展示基线→注入→故障→清理→恢复，不包含组网图。

65日常检查=文本56（53审查迁移+3新测）、视觉5、B8 1、8K 1、通信2；公开名与实际证据逐条见[测试报告压缩包内的regression-evidence-index.json](https://github.com/spike677/vllm_ascend_op_fi/raw/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206/b3-screenshots-report-20261206-r2.zip)。不能写成65项都在同一新窗口重跑。L3逐请求/位置/owner资格与正式负例证据尚未完成；本说明不代替登记表。

配置实测独立归档：第1行效果偏离，第8行启动失败；原件SHA见测试报告配置章节。训练仅源码方法。后续验收至少核对安装与模型身份、实际模块、配方、两个owner、各rank消费、故障效果、clean/恢复、负例与资源归零，再按精确组合登记。

## 附录A 65个公开名的逐项设计映射

每项状态均指rc1日常实测；不代表L3登记。实际层号来自运行时语义选点，不在本表伪造固定层号。完整固定配方和SHA见catalogue-65.json。

**A01 weight.requant_bias（库行2）**

层次：用户模型；对象：权重；原语：weight_requant；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A02 weight.sign_corruption（库行2）**

层次：用户模型；对象：权重；原语：weight_sign；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A03 activation.swiglu_precision（库行3）**

层次：AI框架；对象：激活；原语：mantissa0；范围：decoder.swiglu_output（SwiGLU 输出）；配置：text；状态：日常实测，L3未完成。

**A04 rope.position_clip（库行6）**

层次：AI框架；对象：RoPE；原语：position_clip；范围：attention.rope（旋转位置编码调用点）；配置：8k；状态：日常实测，L3未完成。

**A05 projection.input_attenuation（库行7）**

层次：AI框架；对象：投影；原语：input_gain；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A06 mlp.contribution_loss（库行7）**

层次：AI框架；对象：激活；原语：zero；范围：decoder.mlp_output（MLP 输出）；配置：text；状态：日常实测，L3未完成。

**A07 quant.saturation（库行9）**

层次：CANN；对象：量化；原语：saturation；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A08 quant.batch_scale_crowding（库行10）**

层次：CANN；对象：量化；原语：batch；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：b8；状态：日常实测，L3未完成。

**A09 quant.scale_overestimate（库行10）**

层次：CANN；对象：量化；原语：scale_over；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A10 quant.activation_requant（库行11）**

层次：CANN；对象：量化；原语：requant；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A11 lm_head.vocabulary_collapse（库行12）**

层次：用户模型；对象：权重 / LM-head；原语：vocabulary_zero；范围：decoder.lm_head（词表投影）；配置：text；状态：日常实测，L3未完成。

**A12 kv.key_quant.int4.token_post（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A13 kv.key_quant.int4.head_post（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A14 kv.key_quant.fp8_coarse.token_post（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A15 kv.key_quant.fp8_coarse.head_post（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A16 kv.key_quant.int4.token_pre（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A17 kv.key_quant.int4.head_pre（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A18 kv.key_quant.fp8_coarse.token_pre（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A19 kv.key_quant.fp8_coarse.head_pre（库行14）**

层次：AI框架；对象：KV；原语：key_quant；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A20 attention.alias_write_loss（库行15）**

层次：AI框架；对象：Attention；原语：alias；范围：attention.full_attention_backend（全注意力后端）；配置：text；状态：日常实测，L3未完成。

**A21 vision.compute_precision（库行16、20、32）**

层次：AI框架；对象：视觉；原语：compute_precision；范围：vision.patch_conv3d（视觉 Conv3d）；配置：vision；状态：日常实测，L3未完成。

**A22 vision.spatial_padding（库行17）**

层次：AI框架；对象：视觉；原语：padding；范围：vision.patch_conv3d（视觉 Conv3d）；配置：vision；状态：日常实测，L3未完成。

**A23 vision.output_gain（库行17）**

层次：AI框架；对象：视觉；原语：gain256；范围：vision.patch_conv3d（视觉 Conv3d）；配置：vision；状态：日常实测，L3未完成。

**A24 norm.output_gain（库行18）**

层次：AI框架；对象：Norm；原语：gain256；范围：decoder.input_and_post_attention_norm（注意力前后归一化）；配置：text；状态：日常实测，L3未完成。

**A25 lm_head.accumulation_precision（库行19）**

层次：AI框架；对象：权重 / LM-head；原语：accumulation_precision；范围：decoder.lm_head（词表投影）；配置：text；状态：日常实测，L3未完成。

**A26 projection.input_buffer_swap（库行20）**

层次：CANN；对象：投影；原语：input_buffer_swap；范围：decoder.native_residual_projection（残差输入投影）；配置：text；状态：日常实测，L3未完成。

**A27 vision.operand_quant（库行20）**

层次：AI框架；对象：视觉；原语：operand_quant；范围：vision.patch_conv3d（视觉 Conv3d）；配置：vision；状态：日常实测，L3未完成。

**A28 weight.scale_corruption（库行21）**

层次：用户模型；对象：权重；原语：weight_scale；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A29 rope.position_row_swap（库行22）**

层次：AI框架；对象：RoPE；原语：position_row_swap；范围：attention.rope（旋转位置编码调用点）；配置：text；状态：日常实测，L3未完成。

**A30 projection.nonfinite（库行23）**

层次：AI框架；对象：投影；原语：inf_last；范围：decoder.final_mlp_output_projection.last_valid_token（末层 MLP 输出投影）；配置：text；状态：日常实测，L3未完成。

**A31 sampling.noise_bias（库行24）**

层次：AI框架；对象：采样；原语：noise_bias；范围：sampler.exponential_noise（采样器）；配置：text；状态：日常实测，L3未完成。

**A32 attention.destination_misdirect（库行26）**

层次：CANN；对象：Attention；原语：attention_destination；范围：attention.full_attention_backend（全注意力后端）；配置：text；状态：日常实测，L3未完成。

**A33 attention.denominator_proxy（库行28）**

层次：AI框架；对象：Attention；原语：denominator64；范围：attention.full_attention_backend（全注意力后端）；配置：text；状态：日常实测，L3未完成。

**A34 norm.variance_over（库行30）**

层次：AI框架；对象：Norm；原语：gain_eighth；范围：decoder.input_and_post_attention_norm（注意力前后归一化）；配置：text；状态：日常实测，L3未完成。

**A35 norm.variance_under（库行30）**

层次：AI框架；对象：Norm；原语：gain8；范围：decoder.input_and_post_attention_norm（注意力前后归一化）；配置：text；状态：日常实测，L3未完成。

**A36 quant.scale_transfer_corruption（库行31）**

层次：CANN；对象：量化；原语：scale_transfer；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A37 quant.requant_path（库行31）**

层次：CANN；对象：量化；原语：requant_output；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A38 vision.input_quant（库行32）**

层次：AI框架；对象：视觉；原语：input_quant；范围：vision.patch_conv3d（视觉 Conv3d）；配置：vision；状态：日常实测，L3未完成。

**A39 quant.rounding_bias（库行37）**

层次：CANN；对象：量化；原语：floor；范围：decoder.dynamic_quant_projection（动态量化投影）；配置：text；状态：日常实测，L3未完成。

**A40 comm.allreduce_quant.entry（库行38）**

层次：AI框架；对象：通信；原语：communication_quant；范围：tp.collective_buffers（TP 通信缓冲区）；配置：communication；状态：日常实测，L3未完成。

**A41 comm.allreduce_quant.native（库行38）**

层次：AI框架；对象：通信；原语：communication_quant；范围：tp.collective_buffers（TP 通信缓冲区）；配置：communication；状态：日常实测，L3未完成。

**A42 matmul.accumulation_range（库行39）**

层次：CANN；对象：投影；原语：accumulation_range；范围：decoder.local_column_projection（本地列切分投影）；配置：text；状态：日常实测，L3未完成。

**A43 kv.misdirect.in_block（库行40）**

层次：AI框架；对象：KV；原语：misdirect；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A44 kv.misdirect.cross_block（库行40）**

层次：AI框架；对象：KV；原语：misdirect；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A45 kv.tail_corruption（库行41）**

层次：CANN；对象：Value缓存；原语：kv_tail；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A46 weight.bitflip_sign（库行通用）**

层次：用户模型；对象：权重；原语：generic.bitflip_sign；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A47 weight.zero（库行通用）**

层次：用户模型；对象：权重；原语：generic.zero；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A48 weight.random（库行通用）**

层次：用户模型；对象：权重；原语：generic.random；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A49 weight.precision（库行通用）**

层次：用户模型；对象：权重；原语：generic.precision；范围：attention.output_projection（全注意力输出投影）；配置：text；状态：日常实测，L3未完成。

**A50 activation.bitflip_sign（库行通用）**

层次：AI框架；对象：激活；原语：generic.bitflip_sign；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A51 activation.bitflip_exponent（库行通用）**

层次：AI框架；对象：激活；原语：generic.bitflip_exponent；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A52 activation.zero（库行通用）**

层次：AI框架；对象：激活；原语：generic.zero；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A53 activation.nan（库行通用）**

层次：AI框架；对象：激活；原语：generic.nan；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A54 activation.inf（库行通用）**

层次：AI框架；对象：激活；原语：generic.inf；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A55 activation.random（库行通用）**

层次：AI框架；对象：激活；原语：generic.random；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A56 activation.precision（库行通用）**

层次：AI框架；对象：激活；原语：generic.precision；范围：decoder.generic_activation（归一化与 SwiGLU 激活）；配置：text；状态：日常实测，L3未完成。

**A57 kv.bitflip_sign（库行通用）**

层次：AI框架；对象：KV；原语：generic.bitflip_sign；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A58 kv.bitflip_exponent（库行通用）**

层次：AI框架；对象：KV；原语：generic.bitflip_exponent；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A59 kv.zero（库行通用）**

层次：AI框架；对象：KV；原语：generic.zero；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A60 kv.nan（库行通用）**

层次：AI框架；对象：KV；原语：generic.nan；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A61 kv.random（库行通用）**

层次：AI框架；对象：KV；原语：generic.random；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A62 kv.precision（库行通用）**

层次：AI框架；对象：KV；原语：generic.precision；范围：attention.new_key_all_layers（全注意力缓存）；配置：text；状态：日常实测，L3未完成。

**A63 logits.nan（库行通用）**

层次：AI框架；对象：Logits；原语：generic.nan；范围：decoder.logits（logits）；配置：text；状态：日常实测，L3未完成。

**A64 logits.inf（库行通用）**

层次：AI框架；对象：Logits；原语：generic.inf；范围：decoder.logits（logits）；配置：text；状态：日常实测，L3未完成。

**A65 logits.random（库行通用）**

层次：AI框架；对象：Logits；原语：generic.random；范围：decoder.logits（logits）；配置：text；状态：日常实测，L3未完成。

全部67个内部配方（含三个视觉别名的各自摘要）另见internal-recipes-67.json；不能用主公开名摘要冒充另一内部配方。
