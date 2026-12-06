# V4 特征档案与 row13 迁移方案（未经现场证实）

本稿是2026-12-06的静态准备。历史回传、公开源码和现场实装是三种不同依据；所有候选适用结论均为 **未经现场证实**，`injection_enabled=false`、`qualification_granted=false`。没有在V4或Qwen0.30上运行本稿代码，也没有新增注入代码。


## 2026-12-06 T0–T7更新（下文历史缺件以本节为准）

|来源|已确认的现场事实|仍待证/适配动作|
|---|---|---|
|T0/T1/T3|0.30重点文件47个公开SHA一致；镜像ID=e582ec3a…，RepoDigests空|T8完整差异；image ID不能代替repo digest|
|T5|43层(0–42)全MoE，256全局/32本地专家、shared=1|实际量化方案/分片宽度等T10；不套dense配方|
|T5|router为_compute_router_logits→_apply_router_linear，另有模型F.linear分支；topk float32权重/int32编号[1,6]由routed_experts.forward_impl消费|插件覆盖真实浮点生产分支，不能只挂gate.forward|
|T5+7token补采|TP/EP实际members=[0..7]；DP1；dispatch/combine NOT_OBSERVED|MC2只是候选，实际可能FUSED_MC2/MC2/ALLTOALL；[48,4096]旧说法已撤回|
|7token补采|7-token单请求、生成[868]，8rank各2步骤；层0/3模块边界7行，未见padding|模块边界不能排除prepare内部padding；见post-prepare契约和新观测单|
|T5|compressor层2–42；indexer偶数层2–42；compress_ratio=0/4/128|cache对象/写读/页代际分别取证|
|T5|SWA[19928,32,1,512]BF16；latent层2–42同shape|不同角色独立契约|
|T5|compressor state两种FP32布局；indexer state FP32；indexer K[19928,32,1,128]INT8+scale[19928,32,1,1]FP16|独立角色，不混为普通KV key；scale不能漏恢复|
|T7|R13_OWNER_NOT_ACTIVE是stop no-op、exit0|旧F6无效，非法参数/错owner/缺rank重新验收|

插件CPU接口见fault_injection/b3/model_plugins.py；缺valid_padding_rows或combine_output_request_join即WAIT_EVIDENCE，不安装provider。T2的Qwen量化分布另外保存在逐模块方案档案，不能外推V4。

## 1. 证据身份

- 历史部署：.87，DeepSeek-V4-Flash-0731-W8A8；回传为vLLM `0.30.0+empty`、vllm-ascend `0.30.0`、CANN9.2.1、TP8/eager、max_model_len=4096、max_num_seqs=1。这些是旧实例的文字记录，不是当前机器探查。
- 本地已有：11-25 D0/D1结构与库数量/部分SHA记录；11-26 P2干净绑定与G0；11-30 S3/S13分阶段总结。每rank126库、1477模块、43个KV条目只是统计，不能据此还原完整清单。原文件仍在黄区，缺失项保留null。
- 公开参照：[vllm-ascend v0.30.0](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.30.0)，本次解析到提交 `c09d3e20b9c45c80b34ae3781440d90904a44023`。审查了模型、DSA、indexer及MoE相关8个文件；各文件内容与Git blob身份核验结果、SHA256、定位行见 [v4-evidence-review.json](v4-evidence-review.json)。公开内容只作参考，现已由T1/T3及public030复核T1 45个、T3额外2个路径一致；完整公共Python目录3193文件已确认一致，生成TBE的52个文件仍独立待身份。
- 未审查完整upstream vLLM依赖闭包、Native/CANN实现和所有通信路径。黄区必须给出实装来源与SHA；若有差异，取差异文件继续审查，不能换成公开SHA强行通过。
- Qwen0.30不能借用这些V4证据。12-01主线存档H21将14/40身份更正为0.26 R6，H28停止38的0.30路线；本轮已收到T0–T4文字原件，支持结构设计；模型量化身份等T9，正式适配仍待新组合验证。

## 2. 特征档案草稿

|特征|历史回传/公开参照|当前档案结论|
|---|---|---|
|attention|旧记录有DSAAttention。公开模型使用DeepseekV4Attention、AscendDeepseekSparseAttention和DSA backend|稀疏/压缩attention候选；实际对象类型与执行路线待齐，未经现场证实|
|KV|旧条目0–2为 `[19930,32,1,512] bf16`，第3条为 `[19930,2,1,2048] fp32`|无法仅凭shape确定是哪个decoder层的哪类cache；不写死“第3层=indexer”|
|cache角色|公开`ops/dsa.py::_build_kv_cache`区分compressed、SWA、compressor state、indexer state/K/scale等，受compress_ratio与硬件能力分支影响|需分配对象→层→cache角色→writer→reader→释放代际的join；latent/indexer分类均待现场|
|RoPE|公开模型、DSA模块包含独立rotary/索引器相关入口|不能直接复用Qwen融合mRoPE或V2 MLA布局；cos/sin与实际消费者待证明|
|FFN/MoE|旧记录有DeepseekV4MoE、SharedExperts、AscendRoutedExperts；G0记录num_hash_layers=3推导层3为首个非hash候选|层3是候选，不是该次named_modules实证；hash与分数路由、shared/routed专家分别记录|
|router/选择器|公开模型存在内部router和外部F.linear两条分支；公开AscendMoERunner还会按gate状态选择内部计算|真实分支未知。只观察gate.forward可能漏掉F.linear或融合路径；必须采集真正的浮点分数生产与选择消费|
|量化|模型名/记录标W8A8，完整量化描述未到本地|普通线性与专家GMM分别核方法类、scale、dtype、布局，不把W8A8名字作为实现相同证明|
|TP/EP/CP|P2报告enable_expert_parallel=true，但expert_parallel_size/ep_ranks=null|T5实际TP/EP均为[0..7]，DP=[0]；CP仍待证。CP未证明，不从DP1推出没有CP|
|视觉|完整模块清单与config不在本地；公开源码含条件性的vision/hash路由支持|当前制品视觉塔存在性null；不能用“V4”模型名一概判无视觉|
|入口绑定|P2八rank报告无实例级覆盖，execute_model/sample_tokens有contextlib包装，compute_logits为模型方法|可作为旧实例干净绑定记录；新实例重新比对self/func、来源和SHA，不能拿短SHA作为安装准入|

公开代码定位：[模型MoE分支](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/models/deepseek_v4/model.py#L269)、[内部router判断](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/fused_moe/fused_moe.py#L247)、[cache角色分拆](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/dsa.py#L232)。均须完成实装SHA及运行分支核对后，才可用于该现场。

## 3. 角色解析与逐项适用矩阵

按12-02方案，特征档案来自census，角色表定义结构/量化/布局/调用顺序、hook种类、真实消费者和源码约束；解析器只给候选，不安装hook或授予资格。

|角色|V4候选位置/边界|关键缺件|
|---|---|---|
|norm返回值|decoder norm或真实融合norm输出|每rank实际对象/函数、融合分支、消费者|
|MLP/激活/投影|shared与routed专家分开；不能将专家集合当dense列表|GMM/激活融合、输入行及专家padding，普通与专家量化方案|
|LM-head/logits|ParallelLMHead、LogitsProcessor候选|TP8词表分片、gather/采样的实际消费者，非目标rank合法零写入|
|KV/RoPE|DSA wrapper→实际backend/cache角色|latent/indexer/swa/state布局、writer/reader、请求/页代际|
|router浮点分数|真实F.linear/内部router/融合kernel边界|不能将`router_logits`参数名就当分数；内部router可能传的是hidden输入|
|选择/dispatch/combine|实际router输出→通信实现→token dispatcher→消费者|同层同步号、topk整数/浮点权重、逆映射、组成员、有效行/填充|
|通信|TP allreduce和EP专家通信分别建角色|实际组、collective序号、张量语义；不把TP入口当MoE combine|
|视觉|仅在现场证明有塔后解析|config、模块清单及实际视觉前向|

完整 [65个公开名逐项矩阵](v4-applicability-draft.md) 区分“适用（语义候选）/需要专门适配/当前范围不适用”；每行都保留 **未经现场证实**。公共8、V4历史第7行init_routing、第13行另列，避免与rc1第7行的projection/MLP代理、或第1/8行配置故障任务混淆。

公开[TokenDispatcher](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/fused_moe/token_dispatcher.py)有MC2、AllGather、All2AllV等不同元数据；AllGather的expanded_row_idx/unpermute不能直接代替MC2或All2All的行归属证据。[通信编排](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/fused_moe/moe_comm_method.py)与[选择器](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/ops/fused_moe/router/fused_topk_router.py)也必须和现场实际分支对应。

## 4. 第13行迁到B.3：CPU方案，不开放V4注入

历史S3有两个owner、每rank changed_elements=255、恢复与审计；S13报告消费者补证和F_PASS，但formal_product_count=0。T7给出旧implementation摘要，但其F6已确定是stop no-op，不能作为负例；仍缺新B.3统一身份及完整逐rank证据。两段相同prompt却称7/8个token，必须用实际token ID、tokenizer和模板差异解释，不能据此编造padding证明。

拟迁移边界：独立`router_score`角色/handler，配置固定变体与配方SHA，接B.3的owner/generation/boot_id、trace和真实选择消费。旧“persistent”标记只作历史范围，必须确认旧实现实际改的是权重、scale还是分数，再决定B.3快照寿命；不能直接复制旧wrapper或用另一机制替代。代码实现留待计划确认。

CPU待验证：浮点分数生产→选择→dispatch契约模型；hash层/错误层拒绝；整数indices不可误改为分数；有效行与padding分离；缺rank/错组/错owner/旧代际/缺消费者/错误源码拒绝；原值逐位恢复；失败路径八计数和审计一致。相同配置使用独立随机源，不影响业务RNG。合成通过只说明契约模型成立，不能补现场的EP成员或消费者。

身份待补：旧实现所有文件清单及SHA、依赖/构建产物、部署/模型/组/参数、S3与S13各自实例/owner/请求/原件SHA；未来B.3候选另有其统一身份，不把旧结果改签成新身份。

负例待补：测试脚本exit=0之外，逐条给被测API/CLI/RPC、实际拒绝码/HTTP状态、stdout/stderr、是否写入、各rank状态与恢复/审计。预期“安全拒绝”须同时证明没有改动或已完整恢复；不能把脚本成功等同产品enable拒绝返回4。

预计CPU方案/夹具4–8小时；现场资料完整后再估B.3实机窗口。第13行可与公共8分开放行，但仅在本项真实浮点生产/消费、身份、效果、恢复和负例均完整后；公共8缺行join不会被row13的F_PASS自动补齐。

最新更正：public030/stack-profile-030.json单列52个构建TBE身份UNKNOWN；公共Python全树3193文件已由黄区过滤清单摘要确认一致（见public030/full-common-tree-evidence.json）。Qwen TP4每rank KV头1已由[20111,128,1,256]现场缓存证明，q头6和线性key/value头4/12仍为推导。

2026-12-06 7-token 更新：已核对负责人档案完整 SHA。模块边界未见 padding 不等于 prepare 内部没有 padding；实际路径仍未知。三路径的独立契约、源码纠正与下一窗口精确观测点见 [契约](v4-post-prepare-contract.md)、[转黄区观测单](v4-next-window-observation.md)、[审查身份](v4-7token-review.json)。
