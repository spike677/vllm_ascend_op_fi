# Qwen4 与 DeepSeek V4.1 交付索引

[跨会话接续](resume-v18.md)提供窗口归属、状态查询、检查点、原件和安全释放步骤。当前任务见[窗口状态](queue-state.json)。

本页只索引两款模型的迁移进度。正式验收候选尚未发布。保留 [选择服务主线的决定](decisions.md)、[Qwen4 41 行](q4-41.md)、[V4.1 41 行](v41-41.md) 和 [逐变体目录](catalogue.json)。库行、公开名、实际部署、计算机理、推理效果和资格分别核对。

[dev1508 使用说明](native-dev8.md)覆盖归一化与位置两类。[Qwen4 第二批](qt8-gates.json)按开发状态逐项复核，见[带载证据](qtl8-review.json)与[单次清理后差异](qt8-state-review.json)。V4.1 的[常规](vt8-join.json)、[长上下文](vl8-join.json)与[无扩展对照](plainvl8-review.json)分别存证。[带载首错](vtl8-failure.json)影响第 22 行。[dev1509](native-dev9.md) 对两个使用该滑窗读者的变体定点回归，[常规第 22 行](vt9-gates.json)与[长窗第 6 行](vl9-gates.json)各过七项。两种配置的带载代表是第 30、22 行。旧部署结论仍以原件为准。两款模型的已验证范围和未结案项继续由各自 41 行矩阵记录。

截至第二批，两款模型各有 12 行、14 个公开变体在蓝区按各自安装制品通过正式 dcat 和 CFE 契约闭环。分项见[决策记录](decisions.md)。第三批从 [GDN 状态读写](gdn28.md)开始。尚未冻结统一制品。

[dev1507 使用说明](native-dev7.md)与[当前目录](catalogue-dev7.json)对应同一 wheel。[Qwen4 双入口](q4-dev7.json)覆盖 8 行 9 个变体，见[索引读者](qad7-readers.json)、[输出对照](qad7-outputs.json)和[七项验收](gates.json)中的 `contract22`。历史结果不合并到新制品的通过数。归一化与位置按[各自角色](role-review22.md)核对。

[dev1505 使用说明](native-dev5.md)配套[变体目录](catalogue-dev5.json)和[首窗复核](identity21.md)。[开发制品准入与回归范围](admission21.md)保留 dev1504 的规则，以下历史七项实机记录对应 dev1503。新制品和旧制品按实际安装身份分别验收。

[两模型源码审查](source-review21.md)分别列出每个原库行的证据、限制和下一项验证。

## 当前执行

内部逐批归档。两款模型可独立完成的开发与验证闭环，再以最终候选的总索引和七项证明统一报请。既有试验包、标签、资格和 LATEST 保持原状。见[量化投影内部验收范围](field-batch21.md)、[QSA 双读者审查](qsa-input21.md)、[dev1505 准入记录](q4-dev5.json)及[首窗无扩展对照](qad2-control.json)。清理后多次 token 差异已完成[同序对照](sequence22.md)，保留首次预热不一致。

## 历史制品 dev1503 的七项验收

[逐部署实测报告](batch1.md)及[逐项回执索引](batch1.json)分别列出行数、变体和重开次数。[七项验收索引](gates.json)按制品与部署保存依据和 SHA。离库 CPU 回归使用同一 wheel，见[安装后模块核验](cpu-dev3.json)。[首批计算分支审查](projection-review.md)附[逐变体复用与重测清单](projection-review.tsv)，旧包结论仅对应旧变体。[队列状态](queue-state.json)单独记录设备窗口。当前为开发分支，不切换 LATEST，无正式资格。

| 条件 | Qwen4 A2 | V4.1 A2 量化小样 |
|---|---|---|
| 1　同一实现与生命周期 | [9 变体](n2-review.json)逐 rank 写入、消费、恢复和空闲审计通过 | [8 变体](vn2-review.json)通过，容量 1 不能共享尺度 |
| 2　安装与回退 | [双构建、安装、升级与回退](install-dev3.json)通过 | 同一制品，验证该模型旧环境升级及残留拒绝 |
| 3　单项隔离 | [CPU 单项拒绝与恢复](../../../../../tools/weekend_lab/test_service20.py)通过，动态插件漏装阻断构建 | 单序列共享尺度被拒，其余 8 个变体仍可用 |
| 4　能力目录 | [9 个公开名、语义和实现](catalogue.json)逐项核对 | 同目录，按实际部署判断可用性 |
| 5　CFE 三操作 | 导出模板调用 registry，9 个变体逐项通过 | 8 个适用变体通过。两边现场 ELF 待验 |
| 6　两张全库表 | [Qwen4 41 行](q4-41.md) | [V4.1 41 行](v41-41.md) |
| 7　用户原生入口 | 原生 vllm serve、独立控制、关闭测量、业务、取消、[无扩展](n2-control.json)和[带载对照](nload1-review.json)均通过 | 原生入口和取消通过，待补无扩展对照。小样无分词器，不承诺聊天 |

两轮关闭均记录 resource_tracker 共享内存清理提示。服务退出码为 0，独立 socket 已移除，卡位确认释放。Qwen4 无扩展对照同时记录 4 个共享内存和 2 个信号量清理提示，带插件的数量相同。保留该提示，单凭计数不能确定根因。以上七项只描述 dev1503 的 A2 实测，不代表新准入变更通过。

[无扩展对照首窗](plainq1-review.json)完成了推理，服务关闭后，测试工具读取无扩展模式已取消的 socket 环境变量，抛出 `KeyError`，没有生成服务退出回执。外层守卫已撤销且两张卡无进程。保留失败记录，不用该窗判定第 7 项。

## 安装顺序及边界

1. 先在独立环境做[只读发现](../upgrade19/)，制品为 `dcatpfi_field-0.1.0.dev1-py3-none-any.whl`，SHA256 为 `1e5714717b9d6783468262d2fb9d91c1bf67f12f948669f4393d8108c004f12b`。先记录实际镜像和启动参数，不能用同名标签代替身份。
2. 历史开发基线为 `yellow-kit-q4-r1` 的 [Qwen4 ZIP](../field18/q4-field18-f202cd51719e.zip) 和 `yellow-kit-v41-r4` 的 [V4.1 ZIP](../field18/v41-field18-839fe369570b.zip)。两份完整摘要、包内文件和 28 + 25 行的原始差异见 [Qwen4 基线](../upgrade19/q4-baseline.json)、[V4.1 基线](../upgrade19/v41-baseline.json)。只作环境准备与授权普查。旧 V4.1 的 tools/PASS 会先作两次注入，只读工作不得执行该路径。
3. 另备全新环境安装唯一产品 wheel。首轮专项制品 `0.5.0.dev2026121501` 来自 `0b0c49e41f353c0dc970364113ea91e1ea512533`，SHA256 为 `3d0c44bce173a7058759d73f1f423336029abf33bb121e7c339edadd28c289b9`。它含量化投影的 8 行 9 变体。两次从 Git 归档构建结果相同，397 个 Python 文件逐一核对。覆盖包或普查包残留时拒绝启动。见[离库安装、升级与回退](install-dev1.json)。
4. [原生入口](native-usage.md)对应 `0.5.0.dev2026121503`，提交 `3742376ed7a4d09b7a54fdb913b9e13ceb242668`，SHA256 为 `7927a37d70666073fee89c797bf868ca55aa2eb0310f60b937d0495b5067ae32`。含通用插件、中间件、Worker 扩展与独立 Unix socket。两次构建同摘要，399 个 Python 文件均与源码一致。见[安装与回退](install-dev3.json)。
5. 蓝区执行器和窗口控制器随验证输入清单分发，不装入产品环境。服务加载产品，执行器只调用安装后的命令和业务接口。按窗口记录工具摘要和原始归档摘要，旧开发窗口的启动方式和附加观测与用户原生命令分开验收。两版只有八个 Python 路径变化，[复用依据](measurement-reuse.json)限定到原语、工作参数、实际消费者、站点、镜像及有效配置均匹配的专项测量。原生入口独立验证。

## 可核对的范围

- [归属总表](ownership.json) 对应 [模块逐件清单](modules.tsv) 和 [169 个重叠路径](overlap169.tsv)。以清单中的 Git 版本为准。构建会从清单读取禁止项并解析整个 wheel 的 399 个 Python 文件，检查直接和间接导入、动态选择及必需插件。清单从 791 个禁止项增至 798 个，原有项全部保留。清单哈希与实测统计见 [安装记录](install-dev3.json)。另核对 4 个发行入口和 3 个动态加载类，实际加载另查安装回执。旧 position_admin 和 engineering_closure 的开发依赖已排除。历史实现与实验原件留在原处。
- [约束扫描](constraints.tsv) 按源码 SHA 及行号列出 27 个服务、适配与验证文件的字面量候选，分类是审查提示。层选择、几何、角色、量化格式和受审框架版本集中在 service_profiles。真实组成员从 Worker 读取，TP8 只有控制试验。NZ 格式、独占存储和实际维度仍逐对象检查。强度按语义版本固定，验证样本的长度及并发不决定服务容量。
- [Qwen4 实测](r5-review.json) 为原生业务请求、安装后的 dcat 和专用开发启动器。9 个变体均有 dcat 证据。[CFE 复核](r6-review.json)含 7 个变体，第 21 行[首错与状态重判](r6-drift.json)保留原 FAILED，清理后状态及新请求通过，未判定单次输出差异的根因。第 31、37 行需补 CFE。[V4.1 小样](v7-review.json)的 8 个变体有两套命令证据，共享尺度需另验多请求。CFE 使用导出模板的三个操作，黄区真实 ELF 单列。第 10 行的[旧尺度传递首错](../upgrade19/row10-followup.md)留档结案，与两项新语义分开。
- [Qwen4 原生启动首次失败](n1-review.json)发生在 Worker 初始化。执行工具清空镜像 PYTHONPATH，导致两个 rank 无法导入 acl.rt，未注入。修正工具后复查 CANN 依赖。
- [四份镜像的启动路径](native-sources.json) 只记录源码。V4.1 [0.32rc1 A3 安装预检](van2-review.json)在无设备容器核对原生插件、CANN、命令行、模型注册与请求格式。A3 现场的闭源算子、真实权重、设备数及 TP/EP 控制待现场确认。首批复核见本页七项验收。其余批次按影响范围另附实测。
