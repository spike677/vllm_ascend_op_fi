# Q1：W4A8 格式适配方案（仅设计）

2026-12-08。对象为固定 Qwen4 镜像中的 ModelSlim W4A8_DYNAMIC 专家权重。未实现、未授予资格，不修改故障数学。每增加一种量化格式，都需完成格式描述、真实消费证明和恢复验证；不是自动支持所有量化模型。

## 1. 已核对的格式事实

依据镜像安装源码 `vllm_ascend/quantization/methods/w4a8/w4a8.py`，其原件 SHA 见完整框架清单；模型元数据 SHA 见 [量化表](q1-layer-quantization.json)。

- 模型 `group_size=0`；此 MoE 方法只支持 per-channel，初始化拒绝 per-group。PLE 的 INT8/group-32 是另一种格式，不能套到专家权重。
- ModelSlim checkpoint 以 INT8 容器存两个 INT4，沿输出维压缩；gate/up 加载合并成 w13，down 为 w2。加载后转置、scale 转换、NZ format cast；普通路径进一步以 INT32 表示八个 INT4。
- expert-list / CANN mega-MoE 分支会 clone 出专家列表，删除原始属性。必须跟踪消费者实际持有的存储，不能修改已经不用的原 tensor。
- scale 原件为 FP32，消费视图可转成 INT64 容器里的 FP32 位模式，另有 scale_bias；不能把 INT64 容器当作整数数值随意乘除。
- `_pack_int4_to_int8` 显式使用首元素低半字节、次元素高半字节，但该函数属于加载路径的一部分。checkpoint 到实际 NZ 存储的完整地址映射仍须用测试向量和现场存储验证，不能只凭函数名字确认。

## 2. 格式描述的字段

|字段|此格式的候选值 / 必须验证的内容|
|---|---|
|format_id / revision|modelslim_w4a8_dynamic_per_channel；绑定加载器源码 SHA 与描述文件 SHA|
|logical_dtype|有符号 INT4，补码范围 [-8,7]；禁止按 FP4 解释|
|storage_dtype / packing|checkpoint INT8 两元素；runtime INT32 八元素或 expert-list INT8 视图，按真实分支确定|
|logical_shape / physical_shape|专家 E、输入 K、输出 N；w13 融合 gate/up 的顺序；TP/EP 分片与有效区|
|layout / address_map|ND→转置→NZ 的映射、实际格式号、strides、storage_offset、padding；不猜测 NZ 内部线性地址|
|scales / offsets|per-channel、weight_offset、scale_bias、转换后的 FP32 位模式容器；逻辑通道→runtime 位置|
|owner / generation|原存储与 clone/list 存储的身份、加载代际、TP/EP 成员、专家全局/本地 ID|
|consumer|实际 apply→MoE runner→GMM/融合算子分支、参数槽与权重存储别名；不只记录外层 apply|
|recovery|实际物理字节范围及快照、写入/消费/恢复事件、在途读取排空、lease 与审计|

描述只能定位已审格式；语义、准入和恢复判定保留在代码契约中。未知 packing、来源或消费者分支一律不注入。

## 3. 四种纯数学操作

先将选中的逻辑元素定位到实际存储字节，在私有缓冲区只改对应 nibble，再以现有受控写入流程落到真实消费者持有的存储。相邻 nibble、未选元素、padding、scale 均不改变。

|操作|INT4 行为|
|---|---|
|sign / 符号位翻转|对所选逻辑 INT4 的 bit3 XOR 1；这是符号位翻转，不是算术取负。例 -8↔0、-1↔7，避免把 -(-8) 的溢出误当同一故障|
|zero|所选逻辑元素编码置 0，保留同字节另一元素|
|random|沿用独立确定性选点、seed 与既有随机语义，在 [-8,7] 内取值；不得消耗业务 RNG|
|bitflip|仅翻选定 bit0–3，禁止翻容器其他逻辑元素；位数和选点是显式参数|

逻辑转储只用于独立参考，不在业务中替换真实 GMM 或重放算子。不能把反量化成 BF16 后修改冒充 INT4 原存储故障。

## 4. 三项语义需负责人决定

|名字|可选定义|建议|
|---|---|---|
|weight.scale_corruption|A：修改实际消费的每通道反量化 scale，关联所有必要派生视图；B：只改 checkpoint scale，故意保留旧派生视图，模拟转换不一致|A 更接近当前产品含义，但新 INT64 位模式、scale_bias 关系需审；B 应独立命名|
|weight.requant_bias|A：INT4 量化码施加固定偏置并饱和至 [-8,7]；B：修改 weight_offset / scale_bias 模拟偏置补偿错误|两者故障不同，不能沿用同名悄悄换数学；选定后版本化登记|
|weight.precision|A：固定减少逻辑 INT4 尾部有效位，并明确截断/舍入及负数规则；B：在更少量化级上重新量化并同步 scale|优先评估 A；B 会改变 scale 与误差含义，应独立配方|

本轮不做上述选择，不因此增加公开名或更改参数。

## 5. 消费与恢复验收

CPU：穷举 16 种逻辑码及相邻组合；跨字节/INT32/输出通道边界；gate/up 融合顺序；ND/NZ 有效区与 padding；独立解码参考；同一 seed 可重现且业务 RNG 不变。错误 shape、布局、未知专家、过期代际、越界、超预算都在写入前拒绝。

A2：记录实际 TP/EP 组、专家映射和 token 路由整数；证明目标专家在当前请求中被路由到，GMM/融合核实际读取所改存储，且读取发生于写入之后、恢复之前。覆盖 w13 与 w2、所走 expert-list 或融合分支；未走到的分支不登记。仅看到 apply 或出现输出变化不构成消费证明。

标准 clean：排空在途真实读取，再按物理字节恢复并校验，包括 NZ padding 与派生存储；新请求完整 logits/回答回到基线，所有 rank 审计与 lease 归零。覆盖单 rank 拒绝、路由零命中、超时、异常后的恢复；恢复未证实时隔离服务，不用重放算子补证明。

C34 的快照/恢复协议作为复用候选；新增布局和消费者必须重新验收。W8A8 的 QSA q/k/v/indexer 也需新的角色范围与实际 INT8 消费证明，当前 C32/C33/C34 没有可直接开放的 Qwen4 名字。
