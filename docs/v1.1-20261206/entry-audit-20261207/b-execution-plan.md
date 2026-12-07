# B 批执行记录

依据负责人附件 `165f8862-6bdf-41ae-8a41-3f160c90e6d9`，2026-12-07 开始。A 检查点为 `50067f04`；本批继续在 `codex/blue-v11-contracts-20261207` 开发，rc1、标签和 LATEST 不变。

顺序：C01/C02 → C04–C07 → C32–C35 → C08/C09 → C10 → C13–C15 → C22 → C24。以上18项加条件契约 C03 共19项；C03只有真实消费者需要时处理。每组 CPU 和无设备检查通过后，A2 TP2执行基线、实际注入、命中和消费、标准clean、完整恢复和双rank审计，再对照受影响名字的 c22 原件。空clean不计故障恢复。

第一组实现：共享模块返回及完整schema的消费者关联；模块输出到复制/alias的边只延续关联，不算数值读取。A2既有ca05原件显示 norm/SwiGLU 的消费者为 npu_dynamic_quant，MLP/attention 经过 maybe_chunk_residual 后进入 npu_add_rms_norm_bias。此历史观察用于准备测试规则，不授予新部署绑定。新增绑定必须来自当前进程实际执行、全部目标和全rank一致的证据，不能通过外部PASS或用户地址输入生成。

|组|状态|A2要求|
|---|---|---|
|C01/C02|ca18双rank 13/13独立复审通过|第3、7、18、23、30行及7项通用激活，完整fault/off logits与c22逐位比较|
|C04–C07|ca19 8/8独立复审通过；C06当前分支未走到|量化入口、真实DQ/QMM、Prepared链和恢复|
|C32–C35|ca21 8/8独立复核通过|真实权重/词表分片、消费及字节恢复；C33按实际N-rank分片|
|C08/C09|ca23四项独立复核通过|LM-head和采样数值消费|
|C10|ca25视觉五项独立复核通过|真实视觉Conv3d参数与消费，视觉实例故障与恢复|
|C13–C15|ca28 C13两项通过；C14/15仍unknown|融合QKV RoPE、MLA预处理内Q/K rotary及pre-RoPE参考重算；按实际分支取证|
|C22|ca31采样故障与恢复独立复核通过|随机采样真实division消费，独立q与业务RNG不变|
|C24|ca33基线完整观测；跨rank局部事实误拒已修，ca35无设备513项通过，复测中|实际TP通信组，N-rank CPU、A2 TP2消费和恢复|
|C03|按实际数据流决定|不透明GDN仅在实际依赖时处理|

实机已观察到绑定6/38、可开启13/65（13 available_unvalidated，52 unknown），ca18的13项故障回归和独立复审均已通过。live绑定仅属于其进程，关闭窗口后新进程必须重新建立；不把实现或CPU通过写成实机通过。每组更新implementation-state.json及本表，先回报第一组。失败保留原件和最初原因，标准clean及审计证明完整后才能继续；共享恢复问题停止窗口。TP4/8只做CPU，不声明NPU验证。故障数学、配方参数、第39行和Native20/26/41不改。

2026-12-07 首轮说明：ca16 在基线消费审查中拒绝，没有开启故障。`maybe_chunk_residual` 的 `x` 只参与形状判断，返回的是另一份 residual；原规则误写成 x 的 alias。ca17 改为元数据角色，必须继续找到真实数值读取。双 rank 各321个目标的原件回放通过，但不计新包实测通过；ca17 已通过本地403项（另3项转镜像）、镜像无设备406/406，正在 ca17-module-w13 重测。详细原件与源码依据见 ca16-observation-rule-review.json。

下一组准备边界：C04 观测真实 scheme.apply 的 layer、输入类型、bias及其原始返回；C05 保存完整 DQ/QMM schema、实际 options（不使用 schema 的默认值冒充本次参数），按同 site/frame/request 关联量化值和逐 token scale；C07 从实际 QMM 返回追踪到 C02 数值读取。第39行不改，Native20仍需后续C26–C28，不会仅凭量化绑定开放。

C06 的 Prepared 分支需要真实 prepare producer、对应 Prepared 对象和一次性 apply/QMM 消费。0.26 普通浮点路径不产生这项现场证据；即使 CPU 模拟通过也不将 C06 标成 A2 已绑定。非 Prepared 路径按明确分支选择不依赖 C06，0.30 的 Prepared 现场结果另行报告。当前321个模块返回的首次数值读取均是已审 DQ 或融合残差 RMSNorm，不需要用不透明 GDN 作为读取证明，C03 保持未绑定。

ca17：SwiGLU 的16条基线/故障/恢复原件独立复核通过（ca17-swiglu-item-review.json），不代表本组通过。MLP项故障时父模块返回被置零，未注入的子模块down_proj旧返回被丢弃；全目录观测错误要求旧返回也有数值消费，导致拒绝。标准clean成功，双rank每个真实MLP目标applied=consumed=12、failed=0。ca18将故障观测范围从全目录改为当前配方的全部实际目标，基线绑定仍查全目录；CPU加入嵌套父/子返回及错误范围负例。ca18重新跑13项。新加入的quant_contract_join.py只是下一组的纯元数据检查器（3项CPU用例），尚未接入运行时、不会解锁量化名字。

2026-12-07 20:40：ca18-module-w14 完成13/13，各16条原始基线/故障/恢复与c22逐位一致，真实消费、标准clean、双rank审计通过，窗口关闭。独立复审见 ca18-module-independent-review.json，实际总耗时2378.17秒。ca19-quant-w15 已启动，预计新增C04/C05/C07及8个量化名字，必须以实际结果为准；C06保持未知。

2026-12-07 21:24：ca19量化8项独立复核通过，实际1768.32秒；各16条（三轮）和c22逐位一致，两个rank每目标applied=consumed、failed=0，clean和审计通过。累计9/38、21/65；原件包SHA `4fdbb4fcbea1c35b426e4e3b4248522407cbf13ce7bb47228a1fcb05215a365c`。ca21权重组已启动，见parameter-binding-plan.md；C06不因同组其他契约通过而升级。

2026-12-07：ca21权重8项独立复核通过，1742.61秒，累计A2实测故障加恢复29/65。ca21窗口内可开启29/65、绑定13/38，关闭后不迁移live绑定。ca22-logits-w17已启动，当前部署数量以新进程绑定回执为准。独立工具修正非词表归属rank无probe字段的读取：必须核对实际全组词表分片与空local_rows，未改产品或原件。原件包SHA 2a50232732b56886e8a77af7a041eaebe3eb393ca6d5426ee8b8628725eb5746。

ca22-logits-w17：LM-head完成16组，logits.random在M2_COUNT_FRAME_JOIN_UNPROVEN拒绝，双rank实际4/4/0，自动clean和新恢复完整logits通过，窗口关闭。原因是execute结束封口先于sample消费，详见ca22-logits-failure-review.json。ca23只补采样帧证据与已批准eager事实门禁；无设备459/459，ca23-logits-w18重跑4项。视觉接线暂存，不进入ca23。

2026-12-08：RoPE独立复核通过，累计故障恢复40/65；ca31当前部署允许41/65、绑定18/38，采样故障回归尚未结束。C24准备见collective-contract-preparation.md。

ca33：双 rank 各516次完整通信调用。decode嵌入层一rank贡献零值时，另一rank输入可在SUM后保持不变；caller_unchanged是局部基线事实，原比较错误地纳入共同帧摘要。ca35保留逐rank原事实及故障模式的强制原输入不变检查，只修共同摘要；原件离线复核共同摘要一致，实际故障仍须新窗口。ca34仅准备无设备检查，未上卡；C20内容已带入ca35但通信窗口未启用KV屏障。

ca35：通信基线绑定19/38、部署可开启42/65，但故障观测CPU/NPU操作数参考字节不一致。16条基线及前2条故障完整logits与c22相同；双rank各1548次真实消费、failed=0，标准clean及资源审计归零。完整16条故障/恢复未完成，不计新增A2通过。原件SHA de3ecef4ae5a5de4a213dab61b1003d1fcd0051a213299547ca5c44d67990fe5，见ca35-collective-failure-review.json。C24单项暂留未通过，独立C20窗口ca35-release-w27继续。

ca35固定输入双卡数值诊断：8案例非零差异0，差异为round的负零/正零。ca37只改参考观测：捕获前用固定小张量实测该后端零符号语义（不用模型操作数、不用业务RNG），全rank政策摘要一致才绑定；故障操作数仍严格逐字节等于独立CPU参考，不归一化实际操作数。通信实现、quant2、Runtime、配方及Native未变。ca36仅CPU夹具缺model_device失败，未打包/上卡；修正夹具后ca37 CPU525通过+3镜像项，无设备528/528，已启动ca37-collective-w29，结果未出。


## ca37 通信闭环与 ca38 只读观测

ca37 通信独立通过，双 rank 各 applied=consumed=12384，failed=0；16组完整回答/logits的基线、故障、恢复均逐位等于c22。耗时1045.552秒；inject 5.227秒、clean 0.322秒（含命令开销）。累计42/65。参考值修正依据当前设备固定输入的舍入零符号实测，不改变故障数学，不忽略实际操作数的任何字节差异。

ca38是只读attention观测候选，CPU 532通过+3项转镜像；无设备安装535/535通过。记录实际backend边界、完整FIA schema/options、有效请求行、输入输出和后继算子；仅形成证据片段，不绑定C11/C12，不注入。源码清单3b9926043ee569026c7446f82158c6d4feddce1518311ac72bb2da1215a30ce2。
