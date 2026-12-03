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
