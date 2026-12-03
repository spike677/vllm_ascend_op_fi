# v1.1 适配架构草案（未发布）

本稿只描述接口和验证计划。P5-B.1 的 wheel、登记、标签和截图文件保持不变。P5-B.2 候选只拆分启动时的逐项准入；不授予 TP4 资格，不改变金丝雀策略。

## 镜像与软件栈

`StackAdapter.inspect()` 返回实际安装路径、包版本、逐文件 SHA、NPU 型号、驱动、固件、CANN、算子 schema 和插件包装来源。`compare(review)` 区分身份不同与技术不适用；缺字段保持未观测，不能填默认身份。只读检查不得安装许可、导入任意 RPC 指定模块或改写框架源码。

源码变化需要重新审查签名和消费链。相同签名不能证明相同语义；预期源码和实际源码的 SHA 不同先列“需要适配”。现场量化制品不同不要求效果值相同，也不能借用蓝区资格。Native 根据已审查的 CANN、torch、torch_npu ABI 逐项检测。

## 模型选点

`Inventory(model_family, roles, sources)` 保存真实 census 中的语义角色、对象路径和来源；`select(inventory, mechanism)` 只返回候选和缺口，不安装 hook。初版在 `dcatpfi_tools/model_adaptation.py`，Qwen3.8 的 49 项选点已用冻结实际 census 作 CPU 精确比较。固定变体仍保留既有第 0 层权重和第 31 层量化投影；不擅自变为全层。

角色包括量化投影、列切分投影、SwiGLU、MLP、RMSNorm、词表投影、全注意力父模块、实际 KV、视觉 Conv3d、采样和 TP collective。融合 norm 的名字只是事件标签，必须存在真实父模块和观测证据。没有对应角色时不按层数拼出目标。V2-Lite 的 MLA 不自动当成 Qwen 全注意力；只读普查后决定是否需要独立映射。

## Native

`NativeArtifact` 固定源码、recipe、编译器、CANN 和库 SHA；`NativeProbe` 在独立子进程中 dlopen 并检查必需符号，禁止调用注入开关。ABI 不同先拒绝该项；重编必须形成新组合及回执，不能把旧 SHA 换名使用。只读 dlopen 的失败不会让推理 Worker 退出。

## TP 通用化

`GroupContext` 应包含 TP/EP/DP/PP 实际成员、局部/全局 rank、组身份和调用代际；禁止从 world_size 猜 rank 对应关系。各类张量需要不同验证：

| 类型 | 必需信息 | 验证 |
|---|---|---|
| 复制型 | 每 rank 的真实输入与相同参数 | 单 rank 失败、全组一致恢复 |
| 行/列切分 | 逻辑区域、局部 offset、消费者 | 各分片边界、完整参考、聚合结果 |
| 词表切分 | 每 rank 词表起止、目标 token 归属 | 非持有 rank 合法零写入，不能省略其证据 |
| KV head 切分 | head 归属、请求/slot/page 代际 | 后续 token 消费、页面回收、禁止覆盖复用页 |
| 通信型 | 实际组、collective 类型、序号 | 缺 rank 拒绝、顺序一致、无挂死、原生库匹配 |
| 批内共享型 | 调度步、有效行、请求身份 | 并发顺序、padding 排除、serial canary |

当前全部 49 项登记的技术约束都是 TP2；P5-B.2 在 TP4 下逐项标“不适用（TP 未验证）”。不能因为关闭了启动级异常就声称任意 TP 可运行。未来已独立审查且不依赖 TP2 的项，可在同一服务中单独放行，其他项继续关闭。

## 宿主与取证

普通路径保留 cursor 增量取证。持久区 v1.1 要新增 Worker query cursor 分页，游标与 owner、代际和恢复状态绑定；摘要计数与证据批次分别校验，clean 不依赖拉完整历史。超限、缺页、重复页和跨 owner 页均需 CPU 与 A2 验证。此次夜间不改 P5-B.1 Worker。

## 验收顺序

先 CPU（选点一致、缺目标、身份漂移、未知 rank、ABI 错误），再无设备安装，只读实机普查后才做开发单循环。Qwen 用原 49 项 census 对照；V2-Lite 先 18/22/39，再 MoE/MLA，未直接适用项只记原因。TP4 今晚只模拟身份，不做实机。任何新组合的资格仍需独立登记，不通过修改描述获得。

## 扩大范围实测对草案的约束（12-04 夜间，候选问题清单）

- 普通站点的请求映射把首步之后都按单token decode校验；18、MLP输出、量化结果饱和在分段prefill中拒绝。未来适配应按实际调度步记录prompt区间和有效行，再验证每段请求归属；不能删掉映射守卫。
- row3 k=3 的标量CPU参考计算、量化结果饱和的完整指纹/数值统计在长请求下出现耗时问题。优化候选必须保持原BF16位模式与证据，不以少算元素替代等价证明。
- row14 的3650-token输入已经完成112调用/512区域的恢复审查；256-token生成观察中，吞吐随decode推进下降。18:18UTC的非阻塞双rank栈分别在after_writer的已保留区域字节求和和消费者的区域检查。这只定位一次采样，未构成完整性能归因。源码中每步遍历累积区域，后续可评估按站点索引、准确维护预留字节总数；真实消费与原字节校验不可省略。
- 持久快照分页解决传输增长，不会自动解决以上模型步骤中的CPU审查耗时。这两项需要各自的等价性与A2验证，不能统称为query优化。
- 此清单仅设计输入；不修改P5-B.1，不把扩大范围观察转成资格，也不预先承诺优化后的数值或性能。

### HTTP 异常与快照新鲜度（row40 实测输入）

第十二窗口中，row40 长输入的故障请求因 NaN 概率无法表示为 JSON 返回 HTTP400；参考宿主进入 C，clean 要求重启。后续 status 的零计数来自 enable 阶段最后成功的快照，而不是故障后的 Worker 观测。原件和完整定性见 night-range-window12-review-20261204.json、night-range-boundaries-20261204.md。

v1.1 的摘要应同时携带每 rank 的观测序号、对应请求/步骤、owner/代际和新鲜度。请求异常后若未取到固定控制边界的新回包，必须把“最后已知计数”与“本次实际计数未知”分开，不能仅以 complete=true 表示当前覆盖完整。分页缺页和传输异常也按同一规则处理。

合法的故障效果（包括非有限输出）与 HTTP 序列化异常需要分别取证；不能把 HTTP400 自动解释为未写入或已恢复。后续如果要从这类异常走标准恢复，须证明请求已结束、所有 rank/异步消费者均排空，再按现有字节恢复、租约清零及新金丝雀证明结算；缺一项仍为 C。这里仅列设计要求，不在夜间观察中放宽 C 或绕过恢复协议。

## V2只读后的选点候选（未发布）

模型适配层新增deepseek_v2_inventory，只接受实际模块路径和已审查的角色列表。22使用独立mla_rotary_input角色，不冒充Qwen full_attention；V2入口只返回18.api_half、22.wrong_row、39.output_proxy的候选。其余49项即使函数源码相同，也标MODEL_PRODUCT_ROUTE_NOT_ADAPTED。六项CPU测试通过，Qwen49项对照不变；V2两个rank与实际普查的82/27/162候选逐项一致。162是准备工具识别的投影候选，不是最终全部运行站点或消费者数量；最终依据原有Projection39Site的LinearBase选择器和实机证据。见night-v2-semantic-selection-20261204.json。此代码未打包、不影响正在运行的R14或P5-B.1。


### R16只读补证

第29窗口已补齐两rank精确函数对象身份：绑定self为目标对象，函数与类forward_oot为同一对象；审查见night-vision-function-identity-review-20261204.json。此结论只补齐元数据证明，不改变准入、不执行视觉前向或注入。V2后续MoE/MLA边界见night-v2-moe-mla-adaptation-plan-20261204.md。


## 接口契约与后续证据

详细输入/输出/失败边界见v11-adapter-contracts-draft-20261204.md。MoE只读R18证明全局_EP对象存在不等于EP启用；必须同时核对parallel配置、MoE config中的实际组和请求执行路径。模型选点已纳入真实MoE父子角色，8项CPU通过，但不因此开启新的V2机制。
