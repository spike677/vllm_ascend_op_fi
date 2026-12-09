# V3/V4 与 M1 跨模型、跨配置验收提案

状态：WAIT_APPROVAL。按附件 229c5b99 修订；V2 已采完并独立复核。没有实施 V3/V4 注入，没有改故障数学、Native、rc1、LATEST。

## 先解决 Qwen4 普通推理非确定性

同实例三轮均为完整 logits 不一致，第二→第三轮 3 条回答变化。不能在这个基线上声称“故障/恢复相对单次基线逐位一致”。建议批准无注入诊断子阶段：

1. 离线定位每题首个差异位置；同模型/镜像/参数/请求去掉全模型普查扩展，只留最小 logits 观测；再无任何探针仅比较 API 回答。API 回答一致不等于完整 logits 一致。
2. 若仍漂移，根据安装源码逐一对照异步调度、状态复用和实际算子分支，每次只改一个服务配置维度。不得预设 MoE/W4A8 是原因，不改权重和官方算子。
3. 找到正常可重复配置后，重做 16×2 全 logits 逐位比较，通过后才进入 Qwen4 注入恢复验收。仍失败则报告，不自行转为容差恢复。

预计 1–3 小时 [INFERENCE]，不是截止时间。Qwen3.8 V3 开发可并行，实机窗口在卡 2/5 串行。

## M1 完成标准

同一候选、能力规则和镜像，接入 Qwen3.8 W8A8 和 Qwen4 W4A8，自动产生注入点总表及 65 名字状态/原因。选点来自实际模块、函数、算子、帧、消费和恢复证据，不按模型路径或某条启动命令预置通过。

“多种启动配置期间不改配置”解释为：只变化下表明确声明的业务启动参数；候选代码、能力配方、审查规则和阈值不随配置改写。启动器保留原业务参数，只进行必要入口/端口/扩展接线，记录精确差异。

| 配置 | 共同参数 | 变化项 | 必须证明 |
|---|---|---|---|
| A | TP2、eager、MTP off、文本 | prefix off、max-num-seqs=1 | 单请求帧/行、消费、clean、恢复 |
| B | 同 A | prefix off、max-num-seqs=8 | 两请求并发；Qwen3.8 B8 两轮各 8 条，choice index 对齐 |
| C | 同 A | prefix on、max-num-seqs=8 | 冷/热同前缀、实际 cache 命中、共享页 owner/释放；不支持则具体拒绝 |

当前实现边界：启动器可以透传业务参数，但 dcatpfi_tools/b3_serve.py:main 仍有 B3_PRIVATE_PREFIX_DISABLED_REQUIRED，明确拒绝 prefix cache。方案 C 不是现成能力；审批范围还须包含该宿主准入和相应共享缓存 owner/恢复接线，只有证明完成才允许打开，不能直接删除守卫。

按三配置安排，不把不支持的 C 默默剔除后宣布三配置通过。TP2+EP 可作为另批替代/扩展，需实际组和 dispatch 证明；存在 EP group 不等于 EP 计算已启用。

范围外负例：MTP、图模式。先 CPU 身份输入负例；实机若框架可启动，证明相关名字 unknown、原因明确且 inject 无写入。若框架启动先拒绝，记为环境前置拒绝，不能冒充产品负例。另测未知方法、缺 rank、错行、状态槽复用、未证实 owner、未排空在途请求。

## 阶段与依赖

| 阶段 | 范围 | 完成标准 | 前提 |
|---|---|---|---|
| V3 | Qwen4 镜像 + Qwen3.8，R1 的 21 名字 | 基线→正式 inject→命中/消费→query→clean→逐位恢复→双 rank 审计；B8 索引对齐 | 确定性已过；底座修改获批 |
| V4 | Qwen4 的 13 模块输出 + 6 输出端 + TP 入口，共 20 名字逐项评估 | 同上；语义不匹配列缺口，不拿其他张量代替 | Qwen4 确定性定位、V3 底座与 MoE 语义审查通过 |
| M1 | 两模型 × A/B/C，同一最终候选 | 每配置总表、65 状态、通用层效果/恢复证据；共享改动后重测影响范围 | V3/V4 单配置通过 |
| 后续 | 投机、稀疏 cache、低位宽格式 | 新契约单独报批 | 本轮只做设计预测 |

20 项是评估目标，不是预先认定兼容。SwiGLU 若藏在 fused experts 内且没有已审浮点边界，应补合法边界或标缺口；gated residual mix/combine 不等于 RMSNorm forward。详见 v2-qwen4-gap-65.md。

## 按机制能力包设计

- **V2 底座**：请求行/状态槽、execute/sample 帧、全 rank 控制、排空/恢复。协议优先独立新文件，最小接入 foundation_binding.py、frame_evidence.py、contract_runtime.py、contract_observer.py、readonly_v2_rows.py。C23/C36/C37/C38 是共享影响范围；CPU 覆盖单 rank 拒绝、缺 rank、超时、状态不明。
- **模块与 MoE 角色**：返回结构、router、共享/路由专家、gated residual 的语义。候选定位与审查规则分离，涉及 model_roles.py、module_contracts.py、role_table.py。原语不改，名字/shape 相似不构成语义等价。
- **输出端/通信**：V2 logits→sampler 索引、词表分片、TP 组、dispatcher 封口，涉及 logits_contract_observer/join、sampling/collective 接线。temperature=0 未经过的随机分支须专门验证。
- **投机包（后续）**：统一草稿/目标/验证帧接口；MTP、DSpark 的 accepted/rejected 和恢复分别审，不能直接复用具体恢复实现。
- **稀疏/索引/递归状态包（后续）**：QSA、QLI、KPool 各自 owner/布局；SWA bounded replay、GLM RecoverSSM 单列子协议。适用模型族和需要的证据见 mechanism-pack-model-prediction-20261209.md。

上述是拟改边界，审批后形成逐文件清单再实现。Native 20/26/41、三个历史阻塞项、第 39 行、配方数学不改。INT8 权重不转接 W4A8 专家；QSA 量化/W4A8 只进入 V5 评估。

## 产出、估时、失败处理

每配置保存原参数/重写差异、候选/镜像/模型配置 SHA、实际函数、注入点表（角色/位置/返回/消费/恢复/缺口）、65 状态、双 rank 原件。黄区配置仅用于安排支持优先级。

[INFERENCE] V2 底座实现/CPU 约 4–8 小时；V3 单配置上卡约 1–2 小时；Qwen4 角色/边界审查实现约 4–8 小时；两模型三配置实机约 6–10 小时，发现新缺口另报。实测普通窗口启动约 250/432 秒，整窗 370/704 秒，不能据此承诺注入恢复时间。

单项失败先 clean、全 rank 审计、健康恢复；共享恢复失败、缺 rank、状态不明则停窗 recovery_required，保留首次原因，不放宽计数或缩范围。每窗≤7200 秒，/home≥10 GiB，结束撤销隔离。旧结果不迁移为新 L3。

## 本次审批请求

批准：①Qwen4 无注入单变量定位；②上述 V3/V4 底座和角色适配；③同候选、两模型、A/B/C 三配置 M1 验收。Qwen4 注入以确定性和语义审查通过为前提。投机/稀疏 cache 新注入、W4A8 权重、V4.1/GLM 实机不在请求内。未批准前继续离线整理及已授权 V0。
