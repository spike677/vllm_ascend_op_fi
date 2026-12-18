# 专用双引擎实例的视觉切换与证据边界

2026 年 12 月 18 日。**dev55 完成四镜像离库安装和 CPU 切换检查。尚未在真实引擎执行 DP2 注入。** 本次没有开设备窗口、修改框架、启用 `dcatpfi_service` 或登记资格。最近的设备记录仍是 [qdpc54](ep-qdpc54.md)。

## 既有实机原件能证明什么

[离库回放](visual-targets-qdpc54-dev55.json)按原 SHA 读取 qdpc54 的两个 API 在启动和停服前的四份快照。原始归档在 `.codex-tmp/dcat-blue-1215-service-qdpc54/evidence.tar.gz`，SHA256 为 `be0075efb4dc27ac6d13c87b904ed2a88415dc258fda487a8fb9da4b85f4c6fc`。设备实际加载 dev54，回放程序安装 dev55。两者的软件身份分开核对。

- Qwen4 W4A8 真实权重，DP2 × TP1、EP2。两个 Worker 的本地 TP 编号都是 0，全局编号是 0、1，各自 TP 组为 [0]、[1]。10 个图文请求正常完成，两个引擎各完成 5 个。整批首错 `COLD_EP_PROBS_CHANGE` 保留，数值差异限于占位行。
- [检查器](../../../../../tools/service_validation/replica_visual_review.py)对两个 TP 组分别检查视觉投影的复制权重和分派。16、17、20 图像变体、32 在两次快照均定位到 `visual.patch_embed.proj`，每个变体的签名跨阶段一致，四个变体的签名互异。该结论限于原实例。重新启动后须重读启动身份、组、选点及许可。
- 停服前各有 4 项正常的编码结果缓存，图像请求输入为零。尚无故障缓存失效或注入后恢复的设备证明。

## 本次实现与反例

[构建](build-dev55.json)使用 `8de72088a2b76078abaa4c8f6c66235a19b8242e`。两轮干净构建一致。相对 dev54，483 个 Python 文件逐字节相同。新增[选点核对](../../../../../dcatpfi_tools/service_replica_target.py)、[单次切换](../../../../../dcatpfi_tools/service_replica_switch.py)及[分层缓存校验](../../../../../dcatpfi_tools/service_replica_cache.py)。没有新增对外监听或启用入口。切换器只处理已经封闭的双入口和视觉投影绑定，依赖调度线程提供真实操作回执。

| 情况 | 要求与本次核验范围 |
| --- | --- |
| 允许开启 | 两引擎先分别预占，再一次并发提交 wait。两侧都须证明排空、投票完成和同代持有。全员准备后核对实际安装的绑定和缓存。 |
| 准备拒绝 | 收到全员同代、确定未改写的证明和空闲审计，才可按未写入处理。 |
| 部分成功 | 已确定的局部拒绝触发按原 owner 与代际回滚。全部恢复、缓存核验、双侧释放和入口确认后才允许下一项。 |
| 未知或超时 | 缺秩、旧回执、迟到、缓存仍有读者、回滚失败或恢复同步不全均保持隔离。禁止单侧重发。 |
| clean | 依据原绑定，不依赖新开启许可。核目标字节、活动绑定、租约、钩子、在途工作、前缀旧块及编码缓存。前端、引擎与 Worker 独立核验。 |

[本机回归](cpu-dev55-final.json)共 897 项，895 项通过，2 项仅适用于 Linux，在下述各镜像中单独通过。[初次安装检查](installed-dev55.json)通过 37 项，[含命令入口的复验](cli-installed-dev55.json)通过 39 项。后者覆盖前者。[切换测试](../../../../../tests/product_tools/test_replica_switch.py)在 CPU 运行安装版 Binding 及视觉适配器，覆盖 Qwen4 的 Conv3d 与 V4.1 的 Linear。[命令测试](../../../../../tests/product_tools/test_replica_switch_cli.py)由 dcat 与 CFE registry 各自解析命令，检查同一开启代际连续两次读取、查询、清理和空闲审计。传输、调度、凭据和缓存回执使用测试替身，未连接实际调度器或黄区 ELF。正式 Controller 拒绝多引擎的保护仍生效。

### 试验许可和组归属

[另 4 项离库测试](permit-dev55.json)在相同安装内容上使用[临时 CPU 夹具](../../../../../tests/product_tools/test_replica_permit.py)，覆盖两组单成员 TP、两组 TP2 和两组 TP8，未给任何真实服务生成许可。旧 Worker 的读取器按传入组的成员集合检查启动身份和目标。传入某一个 TP 组会拒绝覆盖全服务的许可，完整名单按反序传入却仍能通过文件检查。第二个引擎的本地 0 不能代替全局编号 1。更新启动身份、选点或使凭据过期均被拒绝。

后续接线应按实际全局编号检查参与控制的全部 Worker，单独核对各自有序的 TP、DP、EP 组和分片。已有[有序成员检查](../../../../../dcatpfi_tools/service_replicas.py)可复用。许可文件只对本次绑定和期限有效，不能证明调度归属、通信顺序或释放完成。

## 124 四镜像无设备安装

[汇总与原始日志索引](dp2-stacks-dev55.json)逐镜像绑定相同 wheel、安装内容、实测日志摘要和对应的 dev54 对照。临时容器断网，不挂 NPU，检查结束后回收。

| 镜像 | 解析 DP × TP，预期 EP | 角色源码匹配 | 具名变体 / 切换 / Linux 测试通过数 |
| --- | --- | --- | --- |
| [Qwen4 A2](static-q2-dev55-dp2-a.json) | 2 × 1，2 | 51/51 | 4 / 8 / 2 |
| [Qwen4 A3](static-q3-dev55-dp2-a.json) | 2 × 2，4 | 51/51 | 4 / 8 / 2 |
| [V4.1 A2](static-v2-dev55-dp2-a.json) | 2 × 8，16 | 29/29 | 4 / 8 / 2 |
| [V4.1 A3](static-v3-dev55-dp2-a.json) | 2 × 8，16 | 29/29 | 4 / 8 / 2 |

各镜像均核对 33 个 CFE 名称。与各自 dev54 相比，配置解析、框架插件、版本、专家参数、DP2 静态结果、算子及角色源码一致。Qwen4 两镜像仍缺可选 torchcodec，未测视频。V4.1 采用 1017 的完整 40 层配置和量化描述，未验证 .88 的 1214 权重。无设备检查未加载模型、未建立真实通信组，不能授予 TP8、EP16 或 A3 实测资格。

首份 Qwen4 A2 日志解析出现 `TEST_SUMMARY`。原检查器预期一组测试，新增切换与 Linux 检查后有两组。保留原日志，按[检查器](../../../../../tools/service_validation/field_readiness.py)分别验证两组的名称、数量和成功状态。旧单组规则仍适用。V4.1 A3 有交错日志，逐条确认全部测试。未为解析问题重新运行容器。

## 正式注入前还缺什么

[四栈引擎源码复核](engine-review-dev55.json)补查了调度类、执行器和实际引擎构造。框架先构造调度器，再在 EngineCore 持有异步批队列。自定义调度器或执行器均看不到完整状态。两款模型的 DPEngineCoreProc 都以 `resume_scheduler(self)` 释放，不能传入暂停持有人或代际。恢复先改变本地状态再参加 DP MAX。两个 API 停发、调度器布尔值或 Worker 同步均不足以确认双方完成。

沿用[原生接口要求](engine-source52.md)。需由框架提供等价能力，或者另行批准最小的引擎侧接口，在调度线程内完成独占预占、异步队列与缓存读者核验、同代条件释放并交付双侧同步结果。现有 Controller 和 ServiceExtension 仍按单引擎处理，试验许可使用本地 TP 名单。接线还须核全局 Worker 与两个 TP 组的不同职责，保持只读启动与写入模式隔离。不得直接取消检查。

接口可用后先检真实双侧回执、第二引擎拒绝及失败隔离，再以同版制品在授权窗口走 Qwen4、V4.1 视觉的正式 dcat 和 CFE。第 38 行需要多成员 TP 的真实 SUM。保留原生 `vllm serve`、Worker Extension 和必要的 Middleware，测试器独占流量，保持用户设定。当前无自动排队。
