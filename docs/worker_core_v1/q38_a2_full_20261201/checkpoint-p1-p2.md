# 集成检查点：不是最终 A2 v1

分支：`codex/blue-q38-a2-full-20261201`。以 r2.1 a5d155c2 为起点，合入31分支 bcb01198 与 r1说明 c4b06d09。不合入main，不改任何冻结标签或包。未读取黄区实现。

## P0

`spec-matrix.json/.md` 保存41行的原文来源、覆盖语义、处理决定和实现波次。四部分黄区文字、11-24原文及第12行原文的路径/完整SHA在 `input-index.json`。历史编号不等于公共机制编号；库28/35是query_partition_proxy，库8/13转V4，33/34暂缓，25不执行。

## P1 A2 冒烟

固定快照：`17cdb9d083d03ff3d25fd955e53099a92e4ea131bfaf95e32bc1b8725279eb08`。

组合：124卡2/5，A2，Qwen3.8社区W8A8，vLLM0.26/vllm-ascend0.26rc1/CANN9.1，TP2。源模型类经无模型检查为Qwen3_5ForConditionalGeneration。两个rank的最小HCCL all-reduce先通过。

|检查|结果|边界|
|---|---|---|
|18.api_half|产品HTTP两个作用域已通过review_product_mode|该快照证据；不是后续开发代码的最终资格|
|38通信入口|同组Worker两owner，逐rank各2064次applied，16个位置的概率变化，OFF/health逐位恢复，审计清零|独立审查唯一缺项为缺rank HCCL负例；冒烟通过，完整资格仍未通过|

18原件SHA：`8141fe8bc8aa644de4e4f786465301a96221fa0ac0ffe9a0a0d9ce6c514fe5bb`。
38原件SHA：`9c1862d7ad4599cd82ac72040ce098c8af02b61ecc03b5c06b5d229dca84d042`。

远端原件：`/home/dcat-q38-full-20261201/p1-1796139689465605135/`；本地原件在本工作树 `experiments/q38_a2_full_20261201/evidence/`，不提交大体积原件。小型审查与隔离记录随代码提交。

本窗口北京时间12-01 23:41:29至23:54:02。18约368秒、38约371秒（含预检、加载和清理，不是纯算子耗时）。未停止外部容器；只在窗口内监视仅映射卡2/5的非本项目容器；结束后监视已撤销，未改派发器。先前启动依赖遗漏等失败记录保留，不算机制通过。

## P2 与公共接线改动

新增 `dcatpfi_tools`：名称/库行解析、登记摘要、两份cfe、session、registry九个命令、Python dcat兼容层。CLI transport迁出Worker目录；旧import仅转发。可信宿主status增加活动mechanism，避免按错误名称关闭。没有登记任何正式组合。

L3正式门禁核查文件SHA、冻结身份、逐rank两个owner、八计数、真实请求/消费者、区域字节恢复、OFF/health、资源/审计和负例；不能用单个PASSED字段代替。所有未核实协议分支保持拒绝。开发者旧执行入口在蓝区不存在，尚未伪造对接。

CPU最近一轮218项，216通过、2项既有废弃研究入口带理由跳过；原始输出与逐文件SHA见 `experiments/q38_a2_full_20261201/cpu-*.json`。其中包含真实Unix socket/subprocess往返、会话权限/身份漂移负例、公共路径回归、量化逐调用证据缺失拒绝、真实CPU卷积消费者和反向split-K两个owner恢复。单列权重指纹测试曾失败，修复后重跑通过；失败原件保留。

## P3 开发状态与剩余

- A.quant公共引擎：真实scale除法、局部round/trunc、clip、int8与反量化参考；复用quant_call配对和RegionLeases。饱和候选明确以当前scale×0.5，无历史默认值声明。量化输入/scale在真实QMM完成后恢复；配对输出和最终概率单独记录。
- A.precision/视觉：真实Conv3d生产者/消费者移为一个共享模块；compute_fp16与precision_bits复用它，不复制视觉状态机。CPU通过，尚无新精度变体NPU通过记录。
- 第一轮量化实机共914秒，9/37各两个owner，完整恢复和概率变化通过；独立审查因未保存逐调用配对输出旁证明确为NOT_PASSED。原件SHA `338c360cf6c260b2b4a8859675c152a19156a5f6f0fe30a5f598b9b046514156`，不能用汇总计数填补证据缺口。该窗口隔离已经撤销。
- 补证快照 `91cbba06c0dace0174fb7aff676a42ccba7cc28758cf7db8883dbb700df323b4` 在 `/home/dcat-q38-full-20261201/p1-1796141544234372725/` 运行；量化随后为真实图片第16行。仅验收工具保存逐调用旁证，公共运行时没有为此增加状态机。
- 第24行采样示例修正计数：changed记调用，changed_elements另报；采样竞争分数标明不是概率。这项仅CPU回归，仍需新NPU资格。
- 第19行四分片、BF16局部乘法与BF16反向归约实现和CPU实际消费者测试完成。它只接受未量化的本地列分片；不拿量化投影替代，NPU选点仍待核实。
- W5新增三类持久参数算术、LM-head词表归属和256MiB含派生对象预算测试；只读census增加参数对象、读者集合、模型/激活类和词表shard字段。`derived_copy_completeness`始终明确为未证明，尚未接线开放持久机制。
- P3其余波次、所有机制最终身份回归、缺rank负例、L3正式登记、完整dcat用户路径、最终包均未完成。
- 当前等待的问题见 `issues-and-plan.md`，不把未决项默认开放。

所有新增接线都会纳入P4最终身份回归；本检查点不能交作最终v1。
# P3 开发波次补证（不授予最终资格）

- 9 saturation、37 trunc：`quant-proof-review.json` 独立审查 PASSED。两 owner、每 rank 1216 次实际调用，真实 QMM 消费及配对输出、四位置概率、OFF/health 全量 hidden/logits、金丝雀和资源清零均通过。917.71 秒。源码快照 `91cbba06c0dace0174fb7aff676a42ccba7cc28758cf7db8883dbb700df323b4`。
- 16 Conv3d FP16 重算：同一快照，`vision-proof-review.json` PASSED；每 owner/rank 一次真实 encoder Conv3d，1112 个输出元素变化；396.55 秒，两个 owner 完整恢复。后续 decode 没有虚构视觉调用。
- `quant-vision-run-summary.json` 确认上述窗口已经撤销隔离，无外部停止记录。
- 只读普查：`persistent-census-summary.json`，每 rank 64 个真实 MLP、304 个 QMM 投影；两次 4-token 请求观察到 2432 次 QMM、8 次 LM-head BF16 linear。lm_head 与 embed 权重分离，固定 token 10/11/12 属于 rank 0。派生副本完整性仍未证明。
- 第 7 行初次模块输入取证因把未变 int8 行逐元素转 Python 比较而超预算，主动停止本项目容器；557.15 秒、exit 137 来源已记录，非外部抢占。原件保留，不算通过。修正版比较整条受影响行，并在设备上证明其余行完全一致。
- 第 19 行新路线依据普查锁定真实未量化 LM-head `aten::linear`；量化 body 不替代它。反向四块 BF16 累加及真实消费者 CPU 检查通过，实机待审。
- 新增 MLP 最后实际输出行置零、采样配对 score（明确不是概率）、第 21 行持久 scale +0.001 路径；均复用已有租约/生命周期。未完成实机审查的仍关闭。
- 这些结果使用开发验收工厂，不能登记为最终 L3。P4 需冻结统一身份并重跑，P5 尚未交付。


## 最新开发检查点（以本节覆盖上文进行中状态）

组合均为 A2 / Qwen3.8 社区 W8A8 / 0.26 / CANN 9.1 / TP2，以下不是最终 L3 资格。

|项目|最新事实|证据|
|---|---|---|
|9 saturation、37 trunc|两个 owner 完整通过开发审查|quant-proof-review.json|
|16 FP16 Conv3d、internal_recompute、output_gain|三个视觉变体分别两个 owner；真实 encoder 调用与完整恢复通过|vision-proof-review.json、visual-more-proof-review.json|
|7 input_gain|两个 owner 的真实 QMM 输入、配对输出及恢复通过；所在整批因后续19未通过而保持 NOT_PASSED|module-first-review.json|
|19 reverse split-K|第一 owner 实际 LM-head 输出改变且完整恢复；top20 没包括目标列，已补显式目标 token 概率观测，等待重跑|module-first-review.json|
|7 MLP output rows|首次因把 maybe_chunk_residual 的 shape 查询误当数值消费而失败；已固定源码身份、保留租约到真实 add/RMSNorm，CPU 回归通过，等待实机重跑|outputs-first 原件|
|24 exponential noise|两个 owner、两 rank 各4次命中，failed=0，采样分数消费者、贪心拒绝和恢复通过；约312秒|sampling-proof-review.json|
|20 precision 四变体|显式公共名单/路由和实际 Conv 接线完成；输入/权重变化与输出变化分开统计，等待实机|test_conv20_route.py|
|21 scale +0.001|首次在只读普查对CPU辅助scale误调用NPU格式查询而失败，未注入；已修复设备分支并补CPU负例，待重跑|sampling-persistent21-run-summary.json|
|12 LM-head rows|ND 权重行、词表 owner/守卫、真实 linear/sampler 消费者和全权重恢复实现完成，CPU 两 owner 通过，等待实机|test_lm_head_provider.py|

最近 CPU 门禁295项：293通过、2项既有研究入口带理由跳过（cpu-1796145434300120400.json）。实现、验证工具与回执分别保留各自来源哈希。采样实机使用快照9062ad32d335af2fb740f5db53d93109aefb0594c1bdb05f907f151cd0541aae；不能替代其后修改代码的验证。

尚未完成：第2行私有格式真实权重字节备份/恢复证明、未决语义与产品协议、全部公共与外部能力的最终统一身份回归、缺rank等负例、L3登记和真实dcat整条用户路径、最终ZIP和安装检查。所有未核实组合保持关闭。

普查修复后的CPU门禁：297项，295通过、2项带理由跳过，见cpu-1796145912677032100.json。窗口p1-1796145281131718147已解除隔离，没有停止外部容器。


## 开发检查点更新：输出链和持久权重

以下仍是 A2 Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2 开发证据，不授予最终统一身份资格。

- MLP 输出行置零及第19行 BF16 反向 split-K：`outputs-proof-review.json` 通过。每 owner/rank 分别256次、4次调用，failed=0；真实消费者、四步概率观测、完整 hidden/logits OFF/health 和审计通过。第19行 changed=1、applied=4 合法，不伪造每次都有新变化。窗口耗时338.84秒。
- 第21行 scale+0.001：`persistent21-proof-review-r2.json` 通过，两 owner，每 rank 一次持久写、48元素变化、4次真实QMM读取；约305.10秒。原审查器错误地把组owner和provider内部nonce当作同一值，现改为核对完整ticket/worker/generation链；原失败审查与原回执均保留。
- 第12行 LM-head token 10/11/12 权重行：`persistent12-proof-review.json` 通过；约315.14秒。rank0拥有目标行，rank1明确为非目标词表分片守卫；每 rank 四次真实head和sampler关联。不能把rank1记成注入成功。L3新增严格的词表归属守卫检查，未登记正式组合。
- 上述两持久项窗口的隔离已经解除，详见 `persistent21-12-run-summary.json`，没有停止外部容器。
- 第2行实际int8主体为NZ格式29，逻辑245760字节、物理327680字节。新增只读ACL物理存储见证，覆盖padding及scale辅助对象；写入和恢复仍走已有租约，原始地址不能作为入口。实机在审，不能先行判通过。
- 第20行Conv精度四档曾在公共attach阶段因遗漏视觉验证路由被拒，尚未注入。已补齐四个显式变体的视觉来源验证及登记image_grid，旧纯文本路径不扩大；当前重跑中。
- CPU集成310项：308通过、2项有理由跳过，记录 `cpu-1796147771280727600.json`。随后独立第2行审查器增加2项拒绝测试，通过；不将它们误写成前一轮集成已覆盖。

P2协议问题与P3语义问题见issues-and-plan.md；P4最终身份完整回归、正式L3/dcat实机用户路径与P5交付仍未完成。不得以开发波次拼接代替最终回归。


Conv20重跑已闭环：默认8bit、bits4、bits2、to_fp16四档均由`conv20-proof-review.json`审查通过，每档同组Worker两个owner、两rank实际Conv消费、failed=0、全量OFF/health恢复及负例通过。整批472.16秒；源码快照3d211395bd302e4c5f0aab2b5fb3587da3d77d9773747ba2bc17f2bb4f82ab39；原始报告SHA ef9e769c5ab893210409982bf39858d5fe4cde637ee90c8c2797f44cc4e2e9ab。输入/权重的变化元素数与输出变化元素数分别保留，不把输入变化直接当作效果通过。


第2行首轮未通过：prepare时真实QMM参数名为x2，适配器和CPU合成schema错写为weight，守卫在写入前拒绝。见persistent2-first-review.json；同因第1次修复。已按实际schema修改，模型加载前新增schema核对；6项针对性CPU通过，另加旧参数别名拒绝测试。该窗口18:03:39 UTC解除隔离，无外部停止记录。修正版重新在有界窗口验证，不沿用失败记录授予资格。
