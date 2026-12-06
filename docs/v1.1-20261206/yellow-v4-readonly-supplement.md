# 黄区V4最小只读补充包

目的：补齐B.3适配审查的文件身份、真实组、MoE行关联和KV角色。**不注入、不装许可、不修改模型或已验收实现。** 本单供负责人转交；蓝区本轮没有发送消息或操作.87。

历史原件根目录为 `/home/haoran/rc3_r72/V4/`，部分摘要位于 `/home/haoran/rc3_r72/V4-FORMAL-D0D1.md`。优先转交现有原件，不能只再给126库/1477模块计数。每份文件附相对路径、字节数、完整SHA256、采集时间、来源实例/boot_id和rank；不同运行的证据分组，不拼成同一次运行。

|项|最小内容|占卡 / 预计时间|
|---|---|---|
|R1 实装源码身份|vllm与vllm_ascend实装目录的RECORD及逐文件实际SHA256/字节数；版本、安装根、包来源、镜像digest；记录插件和本地补丁。公开tag差异文件给原文或完整diff|读取已有目录/原件不占NPU；约5–15分钟，视目录大小。RECORD可能是URL-safe base64且未覆盖补丁，优先核实际文件|
|R2 制品与结构|实际config.json、量化描述（无权重值）；8rank模块名称/完整类名清单及来源SHA；已有原件中的参数/缓冲shape/dtype/stride；标明视觉塔是否存在|已有文件可直接转交，不占卡；约5–15分钟。若1477清单只在已退出进程未落盘，转入R3现场窗口补，不能按计数重建|
|R3 并行配置与运行组|parallel_config、enable_expert_parallel、sequence_parallel及内部router分支输入；r3 runtime_groups的实际TP/EP/CP/DP/PP大小、成员、当前全局rank/rank_in_group、实际使用的group对象来源|配置/已落盘的同实例runtime_groups不占卡；**缺运行组原件时需活实例**，不能从TP8或enable=true推成员。需新启动时等待.87 0–7窗口，约10–20分钟采集另加加载|
|R4 MoE S8-0|两个独立请求，每个生成8token，记录实际prompt token ID/模板/SHA；候选`model.layers.3.mlp`先核对config和named_modules；逐rank同层同步号的真实gate/F.linear/内部router、选择、dispatch/combine调用序列、shape、有效行数/padding、topk整数/权重和逆映射、后续消费者|需.87 0–7独立窗口，约20–40分钟另加加载。沿用实际dispatcher和工具覆盖；若仍看不到调用，报告缺口，不以零观测判不适用|
|R5 KV分配与使用|逐实际cache对象：所属decoder层、角色（SWA/latent/compressed/indexer/state/scale）、shape/dtype/stride/分配来源；真实writer、reader、block/slot/page代际、使用及释放边界；对第3个fp32条目给对象关联证据|静态分配源码可不占卡；实际使用链与R4共窗，约20–40分钟。不能仅按shape把 `[19930,2,1,2048]` 命名为indexer|
|R6 row13 S13补件|S3/S13原件和各自实现/依赖/部署SHA清单；统一implementation身份缺项；消费者具名原字段及八计数；F6每负例的被测API/CLI/RPC实际拒绝码、HTTP状态/stdout/stderr/逐rank状态，区分脚本exit0|取已有文件不占卡，约10–20分钟；不存在的字段标缺件，不通过重写总结补造。若须复跑负例，另列为后续注入验收，不放进本只读包|

R1–R3不是无条件都能“几分钟、不占卡”完成：已落盘即可取；实际运行组和模块对象缺原件时必须等待实例。这不会阻塞蓝区Qwen0.26及V2-Lite的第一批适配。

## 采集口径

1. R4的两个请求各有独立request_id，max_tokens=8，保存实际完成token数/finish_reason/日志。保持现场已批准的服务容量，实际是串行还是同帧合批都如实记录；原max_num_seqs=1不能证明双请求同帧。若必须扩到2以测试并发join，作为单独启动差异由现场确认，不能静默改配置。
2. 先验证层3是否仍为首个非hash层。存档中的`num_hash_layers=3`和路径是源码推导；当前config不同则记录实际候选及原因，不按旧层号强采。
3. 不只hook gate.forward。公开源码的F.linear/内部router是候选检查点，现场SHA/函数对象对齐后再选只读观测点；逐步分清hidden输入、浮点分数、整数expert ID和浮点权重。
4. 采collective实际TP/EP成员和调用顺序；MC2、AllGather、All2All分别保留自身metadata，不能套用另一分支的expanded_row_idx。有效行、padding、combine输出行→请求和后续消费者缺一项即明确缺口。
5. 无可复用实例或探针覆盖不够时，先交R1/R2/R6和缺件单；现场新启动/探针装卸遵守该窗口规则，不操作其他服务。不要求为了取件升级驱动、固件或切换蓝区栈。

## 交包与审查

建议目录：`identity/`（R1/R3）、`model/`（R2）、`moe/`（R4）、`kv/`（R5）、`row13/`（R6），附manifest.json和SHA256SUMS。缺项在manifest标null、原因、是否需要新窗口。

蓝区收到后先校验原件和实例关联；将每个已审查公开文件标MATCH / DIFFERENT / MISSING。MATCH只允许复用该文件的静态结论，仍须核真实运行分支/绑定；DIFFERENT取实装源码复审；MISSING保持待证。vLLM `0.30.0+empty`不能用vllm-ascend的tag代替其自身源码身份。

Qwen3.8+0.30另建只读组合：沿用R1/R3格式，加Qwen config、量化、逐rankcensus和实际目标/消费者候选；不复用V4的结构矩阵。Native9.2.1另需目标编译器、CANN/HCCL头文件/库/ABI、构建recipe与sidecar；不要求蓝区升级才能开始前两批。
