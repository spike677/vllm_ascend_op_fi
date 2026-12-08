> 2026-12-08 审批调整：本版已撤回待审，不可下发或执行。先完成 0.30 同镜像无设备源码守卫检查及 A2 驱动兼容评估，再修订候选、方案和任务书报批。旧准备包仅保留为审查原件。ca63 的 A2 0.26 回归继续，仅代表同环境回归稳定性。

# 黄区 .86 现场绑定方案（待负责人审阅，尚未执行）

2026-12-08。按单一候选回归计划更新，R1/R2已在ca63独立复核通过；剩余32名回归继续。本方案提交负责人审批，未发送黄区，不代表授权在.86安装或注入。

现场使用宿主卡 4/5、专用容器和回环端口，原有服务及其他卡不动。容器只映射这两张卡时，Ascend 可能把设备重新编号为 0/1；先以容器实际设备查询为准。TP 的全局成员另由运行时读取，不拿物理卡号当 rank。

## 安装内容与启动身份

1. 两窗口统一固定 ca63，源码提交1aa0d59d，465文件：源码清单 `5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`；wheel `c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574`；源码/测试包 `56df22c2ba48213df08995e0d16a73f5f5f7d13d037e2dbe1c42131c14bdc5e7`。本轮镜像无设备658/658，0跳过，18.63秒。蓝区对照原件使用本轮ca63的R1（21/21）和R2（8/8），两窗口都已独立复核；c22继续作为数值基准，不能迁移为黄区资格。
2. 在专用容器离线安装所需基础包和 v1.1 候选 wheel；从安装目录导入 `V11ContractExtension` 及参考宿主。不是只读 kit，不覆盖 rc1 安装，不改已有标签或 LATEST。安装清单逐包列版本和 SHA，记录实际导入路径、源码 SHA；候选文件缺失或身份不符时停止启动。
3. 使用现场 0.30 镜像和只读模型目录；记录镜像 ID/RepoDigest、模型全部文件清单（包括权重分片）的 SHA、软件栈、插件、启动参数。仅 config.json 一致不能证明完整模型相同。以原件包核对黄区已报的 10 个权重分片。
4. 保留本次 TP2/eager/8192/seed42 等推理参数。窗口1明确把黄区原来的 max-num-seqs=1 改为8，以执行B8；窗口2保持同一配置并单独重启。启动差异记录必须列出这项变化。只启用候选所需的控制扩展，不加载其他注入或包装组件；发现额外包装先回传来源。

## 两个窗口与分别收尾

每窗口上限7200秒，独立容器、owner、原件目录和SHA。窗口1：C01/C02 + C04/C05/C07，21个名字；窗口2：C32–C35，8个名字。窗口1发生共享恢复问题，不进入窗口2。

窗口1在以下13项后增加 projection.input_attenuation、quant.scale_overestimate、quant.activation_requant、quant.saturation、quant.requant_path、quant.scale_transfer_corruption、quant.rounding_bias、quant.batch_scale_crowding。B8使用两轮8请求（4/8 token），按choice index关联。

窗口2：weight.requant_bias、weight.sign_corruption、lm_head.vocabulary_collapse、weight.scale_corruption、weight.bitflip_sign、weight.zero、weight.random、weight.precision。新进程重新建立底座及必要的模块/量化消费证据；重点保存CANN9.2.1下ACL实际参数物理恢复的原始字节SHA、布局、大小及归零审计。私有缓冲区roundtrip不能代替真实参数恢复。LM-head非归属rank的零写入必须有实际词表分片证明。

## 每个窗口执行顺序

1. 启动前确认卡和端口空闲、磁盘满足窗口要求，保存普通服务原始参数。候选进程使用独立输出和 socket 路径。
2. 在新进程验证全组实际成员、方法身份和安装来源；先发原始基线请求。通过参考宿主执行 C23/C36/C37/C38 的排空、自己持有的暂停、空 clean、恢复调度及审计。这只建立控制协议，不代替故障恢复。
3. 采当前进程的模块返回和完整算子 schema，逐目标核对有效行和数值消费者。只有本地证据及全 rank 检查通过，才绑定 C01/C02；无法关联、缺 rank、来源变化均保持未知，不从蓝区复制 PASS。
4. 逐项执行下列 13 个名字，每项独立 owner：基线 → 正式 inject（含 M2 有界内部验证请求）→ 故障请求和真实消费观测 → query → 标准 clean → 新恢复请求 → 双 rank 审计。内部验证请求计入调用顺序，不重放第一条、不重置随机选点计数。

   `activation.swiglu_precision`、`mlp.contribution_loss`、`norm.output_gain`、`projection.nonfinite`、`norm.variance_over`、`norm.variance_under`、`activation.bitflip_sign`、`activation.bitflip_exponent`、`activation.zero`、`activation.random`、`activation.precision`、`activation.nan`、`activation.inf`。

5. 请求沿用 c22及本轮ca63 R1/R2 的 8 题 × 4/8 token、temperature=0、seed42 原文。输出同时保留回答、完整 logits SHA、非有限值、每层 applied/consumed/failed、控制命令原件和耗时。模块/量化每目标必须applied=consumed>0、failed=0；持久权重单次改写可被多次消费，要求applied>0、consumed>0、failed=0，合法词表非归属rank按分片证据单列；恢复结果与本次 0.30 基线逐位一致，双 rank 审计归零。
6. 与蓝区 c22及本轮ca63 R1/R2 按相同请求和位置对照。跨软件栈/芯片的数值差异单列，不把“0.26 与 0.30 不同”直接判作恢复失败，也不据此放宽同一实例的精确恢复要求。差异要能定位到算子、布局或框架行为，否则该项保留待审。

## 停止与清理

- 安装身份、方法所有权、实际组或 schema 不符：写入前拒绝，保存全 rank 原因，不尝试覆盖外部包装。
- 单项失败：先停新测试请求，标准 clean，再审计；能证明恢复且服务健康时才可继续下一项。失败原件保留，不改结果为通过。
- clean 失败、状态不明、缺 rank 或公共控制/恢复路径失效：停止整组，不再 inject；readiness 不可用并标 recovery_required。保存线程栈、日志、设备状态和首次失败，停止本任务容器；不恢复其他控制器的暂停，不手工强写旧快照。
- 卡死按现有有界窗口规则处理；只停止本任务容器/控制器，不占用其他卡。窗口结束停止专用服务、确认卡 4/5 与端口释放，保存最终审计、进程清单和 SHA 清单。

## 回传与批准项

回传：安装与环境清单、当前进程绑定结果、两个窗口29项逐项原件/效果/恢复/审计、跨版本差异表、清理回执与整包 SHA。只读评估使用“观测覆盖”；本次真正执行绑定后才报告“绑定 x/38、可开启名字 x/65及状态分布”，不授予 L3。

负责人需要批准的是上述专用 .86 卡 4/5 故障窗口、候选安装及两个窗口29项实际注入；未批准前仅准备文档和离线工具。

## 新增报告口径（附件29fa39f5）

分别报告A2实测故障加恢复通过x/65、当前部署可开启x/65；关闭进程后历史通过数保留，不能把历史绑定当成新部署可开启。每窗口附按fixed_layer分组的契约复用/修改/不可用/未走到数和人工耗时，缺口逐契约列出。C06 Prepared未走到保持未知。能力清单只记录现场eager事实，非eager标unknown，原因“需要eager”；不扩展图模式适配。

算子拦截能力表至少含：契约ID、fixed_layer、实际完整schema或函数对象、入口观测、真实数值消费者、写入/恢复证明、当前状态及原因。module/dispatch入口在eager下具备拦截前提不等于25项均已观测或绑定；native/ACL逐项以CANN9.2.1原件判断。此方案固定身份后仍须负责人批准，未向黄区发起安装或注入。

## 本轮原件与审批材料

|窗口|通过|耗时|原件包SHA256|
|---|---:|---:|---|
|R1|21/21|3742.55秒|`658bf43da0dfb54c780a477e20d03ceaa64d55b6668a07778e843b0cce4f36bc`|
|R2|8/8|1641.01秒|`b2c0a58a8bc75962182c73e54e8311e36904a03b18b9d6e85e53e1ee8d530cbe`|

[R1独立复核](ca63-regression-r1-independent-review.json) · [R2独立复核](ca63-regression-r2-independent-review.json) · [无设备回执](ca63-regression-no-device.json) · [逐文件差异摘要](ca21-ca63-diff-summary.md) · [黄区可执行任务书](yellow86-ca63-execution-taskbook.md)。

取件用同候选的准备包，包含三份原字节基础wheel、ca63 wheel、原始源码/测试包、658回执和R1/R2数值对照摘录；完整原件由两份取件回执的路径与SHA定位，摘录不代替完整事件页。外部启动/执行辅助脚本不改465文件候选身份，也不改kit-a5。准备检查只证明命令生成、路径、卡号、SHA和拒绝分支；未声称黄区NPU已实测。

当前统计：历史各候选累计61/65，单一ca63已独立回归29/61，实时部署可开启数见implementation-state.json。黄区实际模型路径由现场配置；第0步计算全部文件SHA并核对10个权重分片，每个候选服务启动再与预检清单比对。审批覆盖的是.86物理4/5、两个7200秒内的新进程窗口及29名实际绑定/注入。由负责人批准并转交，蓝区不主动安装。
