# Q1：124 上 Qwen4 的只读核查与审批方案

2026-12-08。Q1 只读检查及方案已完成；实际驱动兼容性、模型内存峰值和新环境能力仍待获批实测。目标为官方 Qwen4 镜像 + ModelScope `Eco-Tech/Qwen4-35B-A3B-w4a8`。0.32 只保留参考；黄区 .86/.87 任务书暂停。

## 1. 原回归收尾

ca65 R1 已独立复核 **21/21**，62 分 45 秒；源码提交 `5464d726`，清单 SHA `92ee8198d83f3396c7519fe337ac2a2c2e8c5dfe45bac666cab7cd9ff6029b6c`。请求顺序/参数、完整回答及 logits 与 c22 原件逐位一致，消费与清理审计通过。原件包 SHA `22c0af7a444ed4dfee1c099e955679a73820122129b4e4df4e9a0973aec7138e`；[独立复核](ca65-regression-r1-independent-review.json)。

窗口已关闭，后续 ca65 窗口暂停。历史累计 61/65；单一 ca63 61/61；单一 ca65 21/61；当前部署可开启 0/65。rc1、标签、LATEST 和产品字节未改。

## 2. 镜像身份与 runner

|层次|SHA256|
|---|---|
|官方多架构 index，与负责人提供值一致|bd18973e7c9131dc6ce75437fb41178314becddecdcb71f313190c12d325ddd1|
|实际拉取 arm64 manifest / Docker RepoDigest|79911ba10303695677c1996ba67faddfb40383457fd47ac81fad61ae45c5e22e|
|实际 image config ID|0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7|

RepoDigest **不与 index 字面相等**，但 index→arm64 manifest→config 三层原件 SHA 和引用关系均核对通过，是所要求镜像的 arm64 子镜像。[身份回执](q1-image-identity.json)。黄区实际身份是负责人转述，不冒充取得了黄区原件。

安装版本：vLLM `0.1.dev1+g65ada0c40.empty`、vllm-ascend `0.1.dev7496+g1557e5b95`；对应官方 Qwen4 0-day 栈，CANN 9.3.0.P253。

**正常文本 Worker 固定创建 V2 runner。** 安装源码 `worker/worker.py:_make_model_runner:701` 正常分支直接导入 `worker.v2.model_runner.NPUModelRunner`；`VLLM_USE_V2_MODEL_RUNNER=0` 不能切到 V1。提取实际函数体，在 CPU 替身上分别测试变量未设置/0/1，均选择 V2，见 [回执](q1-runner-selection-cpu.json)。这不是 NPU 启动验证。

V2 源码存在 `enforce_eager` 分支及 `speculative_config is None` 的非推测路径。因此 eager、MTP 关闭可作为 Q2 配置候选；模型 config 的 MTP 层数不等于开启 MTP。Q2 禁用 prefix cache，使用 language-model-only；PLE 使用该镜像的量化 host lookup，不使用明确不支持的 upstream pinned-host prefetch 或 disk_offload。实际能否组合运行由 Q2 验证。

V2 底座待办：实际 runner 生命周期与批次帧；req_states/input_buffers/batch_req_state.req_ids/idx_mapping_np 的请求行关联；execute/sample 的输出消费顺序；TP 成员与分片；异步/延迟 KV 释放；采样 Gumbel 路径；暂停、clean、恢复和全 rank 审计边界。不能靠 V1 路径别名或增补 SHA 开放。

## 3. 模型文件、逐层量化与 65 名预测

[完整文件清单、大小和 SHA](q1-model-file-manifest.json)；[40 层量化表](q1-layer-quantization.md)；[65 名逐项预测](q1-prediction-65.md)。只下载 config、量化描述、索引等元数据；权重的 SHA 来自仓库清单，尚未核对下载字节。

- 14 个权重分片共 **48,859,782,728 字节（45.504 GiB）**；全仓库文件 48,915,313,948 字节（45.556 GiB）。不是此前估计的约 20 GB。
- 索引证明前 8 个分片均为非 PLE，合计 **24.007 GiB**；后 6 个均为 PLE，合计 **21.497 GiB**（含少量 PLE 卷积/norm，不全是可 offload 的表）。
- 40 层：30 GDN/linear attention，10 full attention/QSA。路由专家 256×3×40 个 weight 条目为 W4A8_DYNAMIC；QSA 的 q/k/v/indexer 共 40 个 W8A8_DYNAMIC weight 条目。o_proj、GDN 投影、共享专家、LM-head 和 embedding 为 FLOAT；PLE 表 INT8_SYM。
- 专家 `group_size=0`，加载器支持 per-channel；PLE 另有 group-32。不能按常见 W4A8 的 group128 猜测此制品。
- 现有 R02 角色范围没有自动包括 QSA q/k/v/indexer；现有 INT8 o_proj 权重选择在该模型不成立。所以“模型内还有 W8A8”不等于现有量化/权重名字可直接开启。
- gated residual 使用 attn_hyper_connection / mlp_hyper_connection，不能把 hc_norm 直接当旧 input_layernorm / post_attention_layernorm；MoE 的 fused expert 激活不能按普通 SwiGLU 模块推断；QSA 的 KV/行映射需要实际新契约；MTP 关闭时只审主模型输出端，词表 rank 仍需现场证明。

静态前提分类为 17 项原前提不成立、13 项源码角色候选、22 项运行契约待审、12 项角色适配、1 项第39行不评估。跨环境实测统计仍为：直接复用 0 / 只改数据 0 / 改代码 0 / 新开发 0 / 不可用 0 / **证据不足 65**。静态“不成立”不冒充实测不可用；不授予 L3。

INT4 方案单列：[W4A8 格式描述、数学与消费恢复方案](q1-w4a8-format-proposal.md)。scale_corruption、requant_bias、precision 的语义选项等待决定，当前不实现。

## 4. 容量与存储

124 是 910B4，每卡 32 GiB，TP2 共 64 GiB。非 PLE 文件若理想均分约 **12.003 GiB/rank**，只可作为载荷量级参考；实际有复制参数、NZ/打包转换、视觉/MTP 是否加载、KV/GDN状态、工作区和激活，不能用这个数字承诺峰值。初始 Q2 建议短上下文 1024、max-num-seqs=1、eager、MTP/prefix cache 关闭、文本模式、PLE CPU。

PLE 主机预算按保守整组文件估算约 21.5 GiB 一份、两 Worker 各一份约 43 GiB，另留加载临时副本。宿主 MemAvailable 快照约 345 GiB；从容量看值得验证，但没有实测峰值。分片下载不要求额外解压；若工具另存完整缓存副本，磁盘要按两份预算。

|位置 / 对象|只读观察|方案|
|---|---|---|
|/home，DockerRootDir=/home/docker-system|快照剩余约 30.95 GiB|不足 45.56 GiB 模型加 10 GiB 保留空间；不下载|
|根目录 /|约 6.39 GiB 剩余|不作为模型目录|
|/dev/sdb|约 1.2 TB；无挂载、lsblk 无文件系统，wipefs -n / blkid -p 未返回签名；不属于当前 PV|**不等于空盘或授权可用**。先由管理员确认所有权与数据保留需求，再单独批准初始化/挂载方案|
|现有 LVM|VG 无空闲 extents|不能直接扩展 /home|
|/dev/shm 与 /tmp tmpfs|内存文件系统|不作为持久模型存储|

优先建议：负责人确认可用的新持久卷或挂载点，模型目录至少预留 **80 GiB 可用**（单份约45.56 GiB、10 GiB保留、运行/下载临时余量）。若必须双份缓存，按至少110 GiB。镜像已经安装，不重复计入下载体积；每次启动仍检查 /home≥10 GiB。

仅供归档评估的清单（不删除、不移动）：

|任务目录相对 /home/dcat-q38-full-20261201|大小|处理前提|
|---|---:|---|
|b3-pilot-minimal-r1-20261205|48.69 GiB|含当前全部 B.3 证据，不能整体清理；只能逐个确认已有异地校验副本的历史归档|
|p1-1796218137484134859|7.12 GiB|确认窗口已封口、异地副本 SHA 一致及负责人批准|
|p1-1796272058178677907|约1.80 GiB|同上|
|p1-1796253260647911752|约1.56 GiB|同上|

这些是归档候选而非可删除承诺；当前没有足够已确认可清理空间。原资源回执本地 `.codex-tmp/q1-resources-final/`，[逐文件 SHA](q1-resource-originals-sha256.json)。

## 5. 驱动 25.5.0 → 26.1.0：审批草案

现机版本 `25.5.0.b060`，ascendhal 7.35.23。26.1.0 作为负责人指定目标，依据是黄区运行回报；不能由此判定 124 的固件、内核、其他容器全部兼容。

|组合|现有证据|当前结论|
|---|---|---|
|Qwen4 / CANN9.3.0 +26.1.0|负责人转述 .86/.87 成功|现场参考，124 未验证|
|Qwen4 官方推荐栈|[官方 Qwen4 文档](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/Qwen4-35B-A3B.html) A2 验证版本为26.2.RC1|不是26.1.0的完整兼容矩阵；不擅自改升级目标|
|0.26 / CANN9.1 +26.1.0|当前0.26基线在25.5.0通过；公开 RecSDK 的容器标签含26.1.0-cann9.1.0，但其当前宿主要求另列HDK26.2.0|**不能把容器版本26.1.0误当HDK证明**；保留为待核实并实测|
|0.30 / CANN9.2.1 +26.1.0|本轮未取得精确官方驱动/固件/芯片兼容矩阵|未证实，不能承诺继续兼容|

停止升级执行的前置缺口：适用910B4/当前内核的26.1.0官方安装包及SHA、官方兼容矩阵、现场固件精确版本、25.5.0.b060回滚包和离线控制台尚未全部齐备。不能把当前 version.info 的 compatible_version_fw 字段当作新驱动固件兼容证明。此轮不升级固件；若26.1.0要求固件变化，另行报批。

影响范围是**整台124**，不是仅2/5卡。只读快照见其他容器 `atk_npu_bridge`、`gyl_test`，以及 ATK relay、GitHub runner、kubelet、MindCluster containerd、Docker 等服务与其他登录会话。现有“卡2/5隔离”授权不覆盖全机维护。管理员需协调这些使用者，确认任务排空及不会自动重派。

执行方案（获批且前置材料齐全后）：

1. 固定镜像、驱动/固件、内核、Docker/MindCluster版本、服务状态及原件 SHA；保存恢复清单。准备新旧驱动包、官方安装/卸载说明和远程控制台。
2. 在批准的整机维护窗口停止相关新任务，标准 clean/排空，逐服务保存状态。所有 NPU 无进程后才操作；不关闭未知服务、不删除容器或证据。
3. 按匹配型号的官方升级流程安装26.1.0，必要时重启。不能预写未经核对的卸载命令。检查设备数量、npu-smi、驱动/固件兼容和容器设备映射。
4. 首先用旧0.26普通推理检验，再用 ca63 固定包跑 R1 冒烟子集：activation.precision、norm.variance_under、quant.saturation、quant.batch_scale_crowding（B8两轮按choice index）。基线、正式inject、消费、clean、完整logits恢复与双rank审计齐全；说明这是升级后冒烟，不冒充61项全回归。
5. 0.30 使用原镜像做 torch_npu/基本算子与普通服务启动推理；Qwen4 按 Q2 做普通 Qwen3.8、Qwen4 各一窗。不用无设备检查代替这些测试。
6. 任一旧环境回归或驱动检查失败，停止新任务、保存原件；按官方匹配流程恢复25.5.0.b060，重启后核对版本/设备，复跑旧环境冒烟，再按原状态恢复服务。若固件也被要求改变但未获批，停止，不尝试升级。

停机预估：排空/核对30–60分钟，驱动安装与重启30–60分钟，旧环境及新环境验证90–180分钟，总维护预留约3–5小时；回滚另预留1–2小时。均为估算，不以到时为通过标准。未确认其他使用者维护窗口前不可执行。

## 6. 适配缺口分类

[15条守卫逐项及名字关联](q1-source-guard-impact.md)列全13拒绝、1可接受、1缺失，JSON附每个名字的实际初始化路径推导。关联表不把契约依赖误称为该守卫的实测调用。

|分类|内容|边界|
|---|---|---|
|入口或数据调整|CLI 为 common.cli_args；实际 build_app/ErrorResponse 导入位置；镜像/源码身份；数据目录与启动参数|即使只是入口，仍需最小接线代码和负例；不据此授予语义兼容|
|需改代码|kit-a6 导入与V2请求行；宿主V2生命周期、批量帧和采样结果关联；TP协议适配|按实际源码与Q3原件审查；不通过追加旧源码SHA绕过守卫|
|需新契约或语义扩展|gated residual norm角色、融合MoE激活/专家GMM、QSA KV/消费与延迟释放、V2 Gumbel采样、W4A8存储|保持旧契约；无法证明等价的单独设计，不自动替代原故障|

quant.prepared 结构可接受不等于量化链通过。MLA三条守卫在镜像中变化不代表 Qwen4 实际走 MLA。Native20/26/41和第39行不在本轮修改范围。

## 7. 审批项与下一阶段

|独立审批项|建议决定|执行前还需什么|
|---|---|---|
|存储|优先确认 /dev/sdb 的所有权和保留要求，或指定已有持久挂载点|不能仅凭无签名格式化；若用新盘，另给具体分区/格式化/挂载方案批准；不清理证据|
|权重下载|在存储批准并满足预算后，按清单下载固定制品，逐文件SHA核对|确认目标目录；元数据清单有每文件revision，不从浮动main混取；不执行仓库自带脚本|
|驱动升级|26.1.0 条件方案待批准，暂不执行|官方匹配包/兼容矩阵、当前固件、回滚包、控制台和整机维护协调齐全|

Q2：批准资源与维护方案后普通服务双模型验证，无本项目组件。Q3：获批后 kit-a6 只读普查；Q4：用现场数据报告缺口和 ca66 范围；Q5：范围批准后实现 ca66，再跑0.26全部61、Qwen3.8新镜像R1/R2和Qwen4通用层。当前没有 ca66 产品改动，也没有新 NPU 窗口。

工时：本轮保留操作/回执时间及窗口实际62分45秒；没有可靠人工计时记录，不将工具等待时间冒充人工耗时。Q2以后按阶段记录实际人工与窗口耗时。
