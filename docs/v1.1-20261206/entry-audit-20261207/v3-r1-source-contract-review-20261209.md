# R1 五组源码契约审查与审批稿

状态：等待负责人批准；未登记契约、未出新候选、未开设备窗。旧 r3 保持原字节。

比较对象是实际安装镜像，不把新镜像称为官方 0.32：
- 0.26：`sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702`。
- 固定 Qwen4 开发镜像：`sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`。
- 36 条原件记录（每镜像 15 组及旧 LM-head 3 个文件），从本任务已退出检查容器复制，逐文件 SHA 对照 r3 原件。ZIP SHA256：`2cca5bacdb79f72677d9eb66735780f2af0b98d3615dcf5b6c474bbf09123fef`。
- 完整生成结果：[AST 差异 JSON](v3-source-review-20261209/ast-differences.json)。每组有规范化 AST diff；注释、行号本身不作为语义变化。描述使用现有 `describe_source` 生成器，包含入口、整个本地依赖类、模块级上下文。AST 相同不代替运行时证明。

## 五组结论

| 组 | 实际变化 | 注入点 / 消费者 / 恢复影响 | 判断与边界 |
|---|---|---|---|
| gdn.device | `BaseDeviceAdaptor.fused_gdn_gating` 从 4 参数变为 6 参数，新增 `output_head_major=False`、`output_raw_beta=False`，透传给 kernel；适配器选择从设备类型 if 改为 hardware profile 映射 | 原 `a/b` 仍是读取输入；返回布局和 beta 含义可随新增开关改变。无新增对输入的写入；现有临时张量恢复不改。A2 的 STANDARD 映射仍为 BaseDeviceAdaptor | **默认 False/False 路径语义等价；新增分支不等价**。实际 A2 函数对象、实参及消费须实测。当前产品的“参数名必须恰好 4 个”守卫仍会拒绝，光登记 AST 不够 |
| gdn.kernel | 新增输出行主序/头主序及 raw beta 分支；默认输入偏移与旧版相同，默认输出仍 `(1,batch,heads)`，g 的公式和 sigmoid(b) 不变 | 默认路径仍读取 a/b 并产生数值结果；raw beta 会直接输出 b，不能沿用“b 被数值运算消费”的证明；非默认布局也不能宣称旧结果逐位相同 | **默认 False/False 路径语义等价；新增分支不等价**。编译器/CANN 后的数值与真实读取仍待上卡 |
| quant.dynamic | 新增 `PreparedLinearInput` 及 `prepare_input_for_overlap`；删除原 `_chunk_size` 双 QMM 分支；普通 Tensor 路径仍 DynamicQuant→QMM。权重准备普通 INT8 路径仍转置、NZ、scale 展平 | 普通路径的私有参数替换及 QMM 消费位置可复用；prepared 输入的量化提前，需要现有 prepared 数据流关联；大矩阵分块路径已不同。恢复仍只撤销产品私有替换，不修改框架权重准备 | **需要实测**。普通非分块 INT8 子路径静态等价；整个类不等价。R1 必须逐目标确认实际 Tensor/prepared 路径、INT8 布局及 consumed，不把 MoE 或大矩阵分块作为已兼容 |
| tp.communicator | `DeviceCommunicatorBase.all_reduce` AST 完全一致：`dist.all_reduce(input_, group=self.device_group)`，返回同一输入；构造器新增 `use_all2all`，EP 路由改为显式参数；新增其他通信接口 | 当前 TP all_reduce 的输入/输出别名、实际读取和原位行为保持；EP、checkpoint、弹性通信不在本次结论内。产品恢复协议无改动 | **当前 TP all_reduce 路径语义等价**；实际进程组、rank、函数对象仍按 C23/C38 现场核对，不能据基类推断实际派生实现 |
| tp.parallel_state | `GroupCoordinator.all_reduce`（去 docstring）、`get_tp_group`、模块级 all_reduce 入口 AST 一致；`_all_reduce_out_place` 对 TP 新增 DBO stream 切换；构组新增显式 device_index 和 all2all 传参，增加状态/弹性接口 | 无 DBO 上下文时新增 helper 不执行操作，仍同步委派实际 communicator；DBO 启用时执行边界/流顺序不同，影响消费与排空恢复的证明 | **需要实测**。限定当前 TP2 eager、无 DBO 上下文路径；实际组、帧、排空、恢复逐位一致必须通过。DBO/弹性/EP 不在本次准入结论内 |

以上“等价”仅针对表内受限子路径，不是整个文件、全部配置或模型跨版本输出等价。R1 数值验收仍采用同实例基线→故障→恢复；c22 跨镜像差异单列。

## 额外依赖核对

从同一个已退出容器补取两份原件，未启动服务：
- `vllm/v1/worker/ubatching.py`，SHA256 `051e3557e1d133c55733d454d9bbcc54d1d6f16970b2852f232fd75c7f5f71ed`。`_register_ubatch_function` 在 `_THREAD_ID_TO_CONTEXT` 为空时不调用函数。非空时按线程找到上下文并切流，不能静态当作无影响。
- `vllm_ascend/device/hardware_profile.py`，SHA256 `9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125`。A2 映射 `DeviceAdaptorFamily.STANDARD`；`get_device_adaptor` 将 STANDARD 选为 BaseDeviceAdaptor。现场对象仍要核对。

这些是跨文件依赖，原五组 AST 的本地依赖闭包不会自动证明它们；应在新候选预检和 V3 回执中单列身份与实际路径，不藏在“五组通过”的数字里。

## 待批准的整批实施范围

1. 用当前生成器登记上述五组的固定镜像描述，新文件 `reviewed_source_contracts_qwen4.py`，在 `stack.py` 接入。其余组不登记；旧契约不替换。
2. 同批修 `opaque_consumers.py` 的**准入签名校验**：保留旧四参；仅增加已核实的六参签名（新增项名、位置、类型/默认值均核对，不接受任意 `**kwargs`）。在非默认开关未得到证明时保持拒绝，不能给 raw beta 的复制路径记数值消费。是否实际走默认分支要在开启前观测确认。
3. 同文件观测元数据还存在旧的 `source_sha256=GATING_SHA` 常量：新契约允许后仍会写旧源码 SHA。改为当前已核对的 kernel 身份，仅修证据归属；原语、数值操作、调用次数、真实消费判据和恢复协议不改。此处现尚未修改。
4. 补旧/新签名、错误默认值、错误参数、未审开关、错误源码、真实调用一次及拒绝不记消费的负例；完整 CPU + 两镜像无设备检查。
5. 批准后才出新候选。离线目录必须证明 R1 21 项没有源码/签名/目录崩溃类阻塞；底座动态绑定未建立要继续显示 unknown，不能离线伪造 available。达标后再开 V3 第 1 步。

这里请求的是一次批准上述整批源码契约及其必要的 GDN 准入/证据接线，避免仅登记契约后再撞到四参数守卫。没有提前修改这些产品文件。

## 其余组

完整差异见 JSON 和同目录 `.ast.diff`，不登记、不扩大本轮范围：attention.backend、rope.attention/kernel、native.decoder/norm、sampling.exponential、mla.backend/model/rotary、quant.prepared，以及旧 LM-head 三个文件。缺失文件记录 MISSING，不按空文件作等价比较。尤其 sampling 的旧模块缺失由 A 类逐配方隔离处理，采样器适配另行处理。

## 下一步与通过标准

审批通过后实施整批、出新候选、两镜像无设备检查及离线预测，再按已批准 V3 顺序运行。真实双 rank applied/consumed、失败计数、同实例逐位恢复和审计仍是必要条件。没有新窗口、没有停止 ATK、没有新增标签、LATEST 或 L3。
