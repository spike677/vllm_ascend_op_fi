# 2026-12-02 任务复核与继续执行

依据：附件 a57b8418-ceaf-43f2-be1d-963286a3094d，SHA 与 input-index.json 一致。继续在 codex/blue-q38-a2-full-20261201 工作；不合入 main，不覆盖冻结标签，不读取黄区实现。

|阶段|已有产物|还缺什么|
|---|---|---|
|P0|41 行 spec-matrix、来源 SHA、文字契约对应表、问题清单|6 项局部语义/协议决定尚未收到；没有把原文冲突推断为批准|
|P1|集成 r1/r2.1/31 与公共基线，18 和 38 的 A2 开发证据|这些结果不是最终身份回归|
|P2|registry 九命令、L0–L3、cfe、会话、兼容层及 CPU 向量|参数透传、验收会话摘要与逐机制登记摘要的文字冲突；真实 dcat 用户路径未闭环|
|P3|量化、视觉、模块输入/输出、采样、持久权重的开发证据见 checkpoint|库3、库10外部变体、库11、库32输入转换尚待语义决定；公共 Batch 与32 internal_recompute不因此关闭|
|P4|49 个命名条目的回归计划；本轮补公共调度与严格恢复审查|尚未固定最终身份；全项统一身份、正式 L3、公共/外部/持久 dcat 用户路径仍未完成|
|P5|交付规格已明确|最终ZIP、manifest、双cfe、安装检查和A3合入说明未交付，不拿开发目录充当完整v1|

## 本轮新增发现与修正

旧 product_http_probe 的关闭金丝雀只有一个完整输出观测。它可以支持旧审查器的单次恢复检查，不能独自证明本任务要求的 OFF 和 health 两次完整 hidden/logits 恢复。历史结果保留原结论，不追认成 P4。

补充 `--full-recovery-trace`，仅影响测试工具：复用已审查的 RowsExtension 只读模型/LogitsProcessor hooks；在故障前按最多6次请求找到连续两次全有限且完整输出一致的基线，在 disable/detach/移除许可后各发 OFF、health 新请求，比较每rank所有4步（B8串行金丝雀为32步）的完整张量摘要。HTTP异常也尝试移除观察hooks。机制、产品生命周期和恢复实现不改。

新审查器保留基础产品审查，额外检查 Worker 生命周期身份、不同owner、每rank八计数、两次完整恢复。`changed < applied` 仍合法；写入相同值不是失败。审查器不授予 L3，明确保留算子三层效果、最终身份和 dcat 用户路径门禁。

公共调度按部署分组：18/22共享服务；15因效果请求HTTP400独立排查；39op/39mr因前者效果请求返回NaN序列化错误改为独立服务；18两个方差变体分别运行；Batch和视觉各自独立。Native41/26fia/20共享已审查库与服务，库和构建回执以及源码均在加载模型前核对。每个独占窗口最多两个job，下一job开始前必须确认隔离进程仍存活，结束后撤销监控。

## 验证记录

- 新增针对性CPU检查16项通过。
- 固定0.26镜像中的集成CPU门禁327项，325通过、2项既有研究入口带理由跳过。原件 `experiments/q38_a2_full_20261201/cpu-1796150338391558600.json`，内含逐文件SHA。不是A2实测的替代。
- 首个公共对照窗口源码清单 `df3a3ff2722186caf1aa1ebe4cdc4f323dee3e1d064bad64594f5c8922a76379`，在补充恢复采集前启动，不能沿用为修正版验证。最终实测结果另记，不覆盖该窗口。

首窗口的18/22通过旧口径审查，但缺单独health完整观测；15两owner产品请求和关闭完成，后续效果工具的fault HTTP请求报400。旧HTTP错误未保留正文，暂不能定性。`public-contrast-review.json`明确全部不满足最终P4，原件保留。窗口在2026-12-01 18:41:20 UTC结束并解除隔离，没有外部停止记录。

修正版窗口源码清单 `1e03b2c675e867e04ba914ff8f87340af56f573236f32376e4d07da8c5e42212`：18/22共432.94秒，同组Worker各两个owner，逐rank完整OFF/health恢复已独立审查通过。18每owner/rank applied1932、changed1931、failed0；22均192、failed0。两个owner的最终top5概率均有变化，token/文本未变。见 `public18-full-proof-review.json`、`public22-full-proof-review.json`。它们仍是开发证据，不是最终冻结身份证据，也未验证dcat用户链路。

补充HTTP拒绝正文取证后针对性CPU16项通过；Native作业配置增加后的本地检查17项通过。Native只读核对结果：库SHA `d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274`，原构建回执SHA `e9b36098fe658dc2de1ef3ba3e894cbc2dcfd6845771c926ed5c8f4764f643eb`，与已审查基线相同。

## 必须保持的边界

### 继续执行补充

- 15 独立服务开发审查通过，耗时338.68秒；两个owner的token、文本和top5概率均有变化，完整OFF/health精确恢复。首窗口HTTP400未复现，没有据此声称首轮根因已修复。见`public15-full-proof-review.json`。
- 39op 主产品请求的两owner及恢复通过，随后效果工具的fault请求返回HTTP400，服务器正文为`Out of range float values are not JSON compliant: nan`。这不能填写成合法概率结果，整体保留FAILED。首轮原件位于124的`p1-1796151454011237343`与本地ignored evidence。该窗口370.09秒，2026-12-01T19:03:58.227778Z解除隔离，无外部停止记录。
- 效果工具另有清理缺口：fault/off请求异常后会disable，但跳过detach。已修正为disable成功后仍尝试detach；disable本身失败时不强制拆除。新增错误路径CPU检查，连同公共审查工具33项通过。该修正只在工具，不改变机制、产品生命周期或准入。尚需新快照的A2错误路径验证。
- 39mr 独立服务开发审查通过，耗时395.97秒，源码清单`0ce12e93e064e3f31d398d85dbaa08080ff6139acdaa94edca6312ca956d4956`。同组Worker两owner、逐rank八计数、消费者、独立完整OFF/health恢复及效果页审查通过，见`public39mr-full-proof-review.json`。本快照早于上述清理修正，不混称新修正的验证。
- 第31行原验证入口为GroupClient；新增测试侧的`quant31_options`可信配置，复用已有两个公共31路由和`QuantRowsOptions`，在attach之前明确配置并写入回执。未知选项、其它机制、活跃binding重配置均拒绝。未改产品协议或实现语义；相关CPU40项通过，产品HTTP实机待跑。

- Native 41、26fia、20 已分别通过开发审查：各owner/rank效果请求的applied分别144、192、3648，failed均0，同组Worker两owner、消费者、完整OFF/health恢复成立。41/26fia的top5概率改变，20的token/文本/top5均改变。Native整组556.61秒；该窗口于2026-12-01T19:21:39.581088Z解除隔离，没有停止外部实例。见`public41-full-proof-review.json`、`public26fia-full-proof-review.json`、`public20-full-proof-review.json`及`public-matmul-native-run-summary.json`。
- 三层证据复核还发现公共summary丢弃了已有after_sha256、shape、stride、dtype字段。现补充保留这些字段，并在共享ProjectionConsumerMode中记录实际活跃区域的对象/storage/字节区间/租约身份；39mr记录同一真实QMM返回单元的native值、replacement值及控制参考。仅增加观测字段，不改变替换值、选点、消费者或恢复次序。该共享mode还被18、31和部分外部站点使用，最终身份回归必须包含这些路径；不能沿用旧回执补字段。
- 上述证据变更的针对性CPU44项、配对/消费者CPU12项通过；当前完整CPU362项，360通过、2项原研究入口带理由跳过，原件`cpu-1796152983025458400.json`。这是开发门禁，未授予最终身份资格。
- 第31行两个变体现已通过产品HTTP开发审查（`public31s-full-proof-review.json`、`public31r-full-proof-review.json`）：同组Worker两个owner，每owner/rank效果批次observed3648、eligible/applied/consumed/restored12、failed0；未选中或不适用调用如实保留原因。两变体各两个owner的top5概率变化，token/文本未变，完整OFF/health精确恢复。整组499.36秒，源码清单`215131444667083d1b1fe2ea6ceda758bdd362a58f59362476c6ada9ddeaae2a`。不再用旧GroupClient验收代替产品路径。
- 严格配对审查器`projection_evidence.py`可核对39mr同一实际返回单元的BF16字节、对象/区域边界、rank设备和控制参考。没有这些字段的旧回执不能通过此门禁；未来使用`review_public_integrated.py --projection-proof`显式审查。其CPU及旧公共审查12项通过。
- 统一启动器已接入原28 query-partition、6的8K、14/40和38 Native harness。无模型预检按各入口导入；Native38在固定CANN9.1镜像内构建，不复用A3二进制。28/6/命名与调度相关29项CPU通过。这仅是待跑入口准备，未把历史证据标为新集成实测。

未答复的6项决定见 issues-and-plan.md，不能因为“继续任务”而默认为允许改变机制或协议。能够独立推进的准入、测试工具、实机对照、证据审查继续执行。卡2/5沿用授权的有界独占；不改变其他卡、宿主驱动或Docker入口，不删除外部实例或数据。

## 当前集成检查点

- 完整CPU门禁380项：378通过、2项既有废弃研究路线带理由跳过。逐文件源码与输出见`cpu-1796153907255826300.json`。
- 39op第二次效果请求仍报HTTP400（NaN概率JSON序列化），整体保留失败，不再自动重试同一原因。主产品请求两个owner的14,592个合格调用已核对真实区域字节和消费者，OFF/health完整恢复；错误路径也完成detach，两rank四项审计归零、health HTTP200。只证明清理修正有效，不把无合法概率JSON改判为用户效果通过。见`public39op-error-cleanup-review.json`。
- 第31行/39op窗口于2026-12-01T19:38:52.749410Z结束并撤销监控，无外部停止记录。下一窗口`p1-1796153968441726296`执行39mr配对证据和18 over4，源码清单`b977979e6749042a28d78c2cd30542be0711de464345bd4f5dc5a9718a7a3501`；未完成前不记通过。

- 39mr在新快照`b977979e6749042a28d78c2cd30542be0711de464345bd4f5dc5a9718a7a3501`完成439.23秒回归，严格配对审查通过：8448个实际调用的单元值/BF16字节、对象范围、真实消费者及控制参考核对通过；两owner完整恢复与效果页通过。见`public39mr-paired-proof-review.json`，仍不授予最终身份资格。
- 新增统一目录审查入口，复用原28/6、14/40、38 Native审查规则，另核对实际preflight源码SHA、job.env SHA、作业退出和隔离结束；不修改历史原件来适配新目录。相关CPU29项通过。
- 发现旧RC3打包工具不收录dcatpfi_tools。新增`build_q38_candidate.py`和无设备安装核对工具，用于开发候选检查；明确不是P5最终包，不覆盖旧发行物。

- 开发候选安装检查通过（源码提交`22b10d725ba84758e064d9278e823ab0acdb7a6b`）：三个wheel、435个已安装源码字节核对、registry validate/list与product help及dcat-compat实际子进程均返回0。检查容器没有davinci设备节点且network=none；记录见`candidate-install-review.json`。这是安装候选，未授予L3或P5最终包资格。

- 18 over4新集成开发审查通过：412.01秒；每owner/rank observed/eligible/applied/consumed/restored均1932，changed1932、failed0，两个owner的token/text/top5均改变，完整OFF/health恢复。见`public18over4-full-proof-review.json`。39mr/over4窗口2026-12-01T19:53:54.085157Z结束、隔离撤销，无外部停止记录。
- 新窗口`p1-1796154876185580194`按原3300秒上限执行under4和Batch；源码清单`56d0497f3dea6295df1bfbb6596ceac811195e24ea9dae5c10a93253d3c68393`。本窗口未完成之前不填写通过。
- KV14八变体历史整组耗时1362秒，统一镜像/HCCL预检还需额外时间。已在启动前将该job固定预算设为2100秒，窗口上限按job预算之和加300秒计算（每窗最多两job）；不在运行中延长。单独kv14窗口上限2400秒；预算及入口CPU13项通过。

- under4首轮整体失败（375.93秒），失败点为效果工具`API_TOP5_REQUIRED`，不是两owner产品恢复失败。fault API以解码文本作top-logprob字典键，多枚特殊token均解码为空串，导致部分位置仅1–4个键；已由固定镜像completion/serving.py的实际字典构造源码确认，SHA见`api-token-id-source-audit.json`。原件与失败审查`public18under4-first-review.json`保留。两rank审计归零、health200。
- 最小工具修正：仅公开效果请求增加镜像真实支持的`return_tokens_as_token_ids=true`，数值采样参数、命名变体和top5数量门限不变；原始text照常保存。不从残缺旧响应补造token或概率。加载模型前验证真实CompletionRequest字段；相关CPU26项通过，待A2复测。
- under4首轮窗口2026-12-01T20:01:05.778808Z结束并解除隔离，排队Batch未运行。独立新窗口`p1-1796155337070437384`执行Batch与17；其快照早于token-ID工具修正，不能混称修正版验证。

- 视觉三层效果补齐：开发工具增加真实 chat/completions 图片请求的 baseline/fault/off 概率采集，保留每份原始API响应、token-ID概率键和图片像素SHA，不把图片转成纯文本。33项针对性CPU检查通过（cpu-1796155884536378900.json）。当前运行中的旧视觉快照不含此改动，需另跑A2；不追认旧记录。

- Batch开发审查通过，697.25秒，源码清单cb39e5f31bb955a06fca820c84fcc0f35e8153947ac978940b2e8c44e3f3f688：同组Worker两个owner，每owner/rank applied912、failed0，rank1 changed911；token/text/top5均变化，串行金丝雀及独立完整OFF/health精确恢复。非串行金丝雀负例exit4且health200、审计清零。见public-batch-full-proof-review.json。
- 上述Batch恢复采集是8个B1顺序请求，不能代替真实B8基线稳定性。已额外加入单个API请求列表8项的完整hidden/logits预热（上限6轮、连续两轮有限且精确一致）及B8 OFF/health；串行金丝雀仍保留。32项CPU通过，待新快照实机验证。没有修改GDN kernel，也不把旧开发回执追认为真实B8基线验证。

- 图片与B8补充后的完整CPU门禁393项：391通过、2项既有研究入口跳过；记录cpu-1796156255110351100.json。固定镜像的真实ChatCompletionRequest在无设备、只读驱动库映射条件下接受return_tokens_as_token_ids=true与top_logprobs=5；设备插件缺库的前两次环境检查没有记为API通过。矩阵已由逐行证据重算：23行有部分开发证据，最终身份证据通过数仍为0。

- under4 token-ID修正版实机开发审查通过：407.31秒，源码清单317bc7e8cd379a979910e87c719ff4ba4b40ca233d777b6bc317a7615a9301da；两个owner每rank applied/changed1932、failed0，token/text/top5均变化，完整OFF/health精确恢复。原始三轮每个位置均有至少5个独立token_id概率键，解决了旧工具的解码文本键冲突。见public18under4-tokenid-proof-review.json；第一轮失败原件不变。
- 前一Batch/视觉窗口2026-12-01T20:20:27.927629Z结束并解除隔离，无外部停止记录。旧视觉只通过两owner产品恢复审查（381.20秒），不含三层最终概率证据；新窗口正在用真实图片概率采集复测。

- 视觉17真实图片效果审查通过：411.24秒；同组Worker两owner，每owner/rank applied/changed3、failed0、changed_elements55154，top5概率变化，token/text未变，完整OFF/health恢复通过。实际chat/completions原件、两张效果图片像素SHA和每次响应均保留；见public17-image-effect-proof-review.json。审查器另核对效果回执与恢复回执为相同Worker。
- under4/视觉窗口于2026-12-01T20:35:50.713322Z结束并解除隔离，无外部停止记录。新窗口p1-1796157397685398644单独验证真实B8预热/恢复，源码清单c39481b4406e86abc23f026e1a3ad9ec4b00c12ce8d975c71fe745901d249cdb，上限1800秒；没有把先前串行金丝雀记录改作B8证明。

- 真实B8采集先后发现两个工具接线缺口：复用的row38只读观察器默认限定1行logits；hash-only基线又会清空串行参考ID。分别在作业启动阶段主动停止本项目容器（89.84秒、48.03秒），exit137来自本次docker stop，不是外部kill、OOM或注入失败。operator-abort原件与隔离结束记录均保留。
- 工具最小修正：仅显式hash_only=true时允许完整多行张量SHA采集，并保留既有串行参考ID；原row38默认单行守卫及固定token概率行为不变。真实Torch夹具覆盖串行normal→B8 normal→串行off和默认多行拒绝，27项CPU通过（cpu-1796157623534998200.json），随后用新快照重跑B8。

- B8补验在注入前触发RECOVERY_TRACE_ALL_STEPS_REQUIRED（315.69秒）：旧观察逻辑错误地固定8请求总计4次前向，没有涵盖实际调度分批；本轮没有保存失败trace内容，不能据此判GDN或精度缺陷。两rank审计全零、health200，2026-12-01T20:47:13.039405Z解除隔离。保留原件及b8-forward-count-review.json。
- 最小修正按完整生成量核对：API真实8个choice、completion_tokens=32；逐rank完整hidden/logits，所有实际logits行合计32，存在真实8行调用，两个rank调度行数签名相同。预热仍最多6轮，连续两轮完整张量逐位一致，OFF/health精确一致，不放宽误差。失败/不稳定时保留原始trace。40项CPU通过，下一轮有界验证；若仍不稳定则停止并报具体缺口，不继续盲改。

## 2026-12-02 05:03 检查点（北京时间）

- 真实B8修正版通过开发审查：708.86秒，源码清单a9f8e92e4c560b4651e18598c0e6f9288d143bd0775a1ddbb05b2853e2843ca9。两个owner、两个rank均实际5次前向，logits行数[1,8,8,8,7]合计32；每个owner预热2轮即连续有限且完整张量一致，串行及B8 OFF/health均精确恢复。每owner/rank效果applied912、failed0，rank1 changed911为一次相同值写入，token/text/top5变化。非串行金丝雀负例exit4、health200、全部审计为0。见public-batch-scheduled-proof-review.json。
- 最新完整CPU397项，395通过、2项既有研究入口跳过；cpu-1796158795675104600.json与此次NPU清单共同覆盖的632个源码文件SHA完全一致。checkpoint-20261202-0503.json保留核对和负例原件SHA。
- 最后窗口2026-12-01T21:02:20.181432Z结束并解除隔离；本轮各窗口均没有外部容器停止记录。没有继续占卡。
- P4仍未冻结：45个命名条目等待最终统一身份回归，4个条目因语义未定保持关闭。已实现的工具协议仍有参数透传和会话摘要两项待决定，真实dcat用户路径与正式L3不能越过这些契约问题。39op NaN概率JSON取证仍未通过。P5完整v1未交付，已有安装候选不充当最终版本。后续先完成契约决定和对应实现，再冻结并做一次统一身份回归，避免重复消耗NPU进行不能授予最终资格的整轮测试。

## 负责人新决定执行中

此前六项语义/契约待定状态由 decisions-20261202.txt 取代，原始文字和 SHA 已存档。四个新条目使用规范名并保留旧别名，不修改历史回执。第10行仍以公共Batch为主覆盖；第32行输入448范围均匀伪量化与原内部重算区分。

代码已接入实际SwiGLU、DynamicQuant、QMM、Conv3d边界，参数拒绝前移到任何会话请求之前；capabilities提供部署公共摘要并单列admission_record_sha256。39op效果工具支持实际逐rank逐步非有限统计，不输出伪造概率。完整CPU409项：407通过、2项既有研究入口跳过。

开发NPU窗口 p1-1796173845784136462，源码清单7de0e0f3abae1ab8f9f92fa77f5e5c014d0fc9798446815b675d6ba6b3b2e686，卡2/5，两项有界作业wave_approved_quant与wave_approved_vision；尚未取得结果。P4未冻结，所有最终资格仍为false。

## 2026-12-02 第二轮开发结果

- p1-1796174281999021572：源码清单509f32dad8a02bd6c7eecb0b01968b930b0b385f02297aafd5150b8c753fd32a，量化组696.44秒；第11行失败后停止队列，视觉项未运行。窗口2026-12-02T01:18:02.373444Z开始、01:29:53.841660Z结束，隔离已撤销，没有外部停止记录。
- 第3行两owner均完整命中：每rank/owner应用、消费、恢复256，failed0；changed为186/189，changed_elements为267939/283387。原SwiGLU输出确实变化，但真实量化/QMM和最终概率均未变化。判为当前组合未产生下游效果，不登记、不替换成其它机制。
- 第10行两个owner开发审查通过：每rank/owner应用、消费、恢复、changed均1216，failed0；changed_elements110960。CPU参考、真实QMM消费、原Q与scale不变、区域/资源/金丝雀及完整OFF/health均通过，概率变化。耗时约113.6–114.0倍，仅记录。
- 第11行首个owner故障请求被APPROVED_QUANT_CPU_REFERENCE_MISMATCH阻断，NPU伪量化结果与CPU参考不同，尚无合格恢复回执，不登记。修正采用明确的Torch CPU参考结果送回原设备，由原DynamicQuant/QMM消费，不放宽逐元素门限；另保留NPU候选值、CPU/NPU scale及除法结果的差异样本来定位数值原因。待实机复核，不预判通过。
- approved-second-review.json同时保留整组失败与各条目开发结论，不能把已完成的第10行篡改成整组通过。
- 76b13cba固定规范名/别名路由、持久权重只读会话能力回包和真实dcat子进程冒烟工具。完整CPU413项：411通过、2项历史研究测试带理由跳过。此能力回包不授予资格或安装许可。
- 新窗口p1-1796175098220458002使用清单74eba987b4dcf53c256e012051ee3b27d4bb75708ff21d5765fa9d86795962ef，验证39op和32；与随后第11行的修正分开记源码身份。

- 39op在该快照完成452.09秒实测，public39-nonfinite-proof-review.json独立审查通过。每owner/rank记录12步完整logits，每步248320个NaN、正负Inf均0；首次观测模块边界为language_model.model.layers.0.linear_attn.norm，明确不是kernel起源声明。真实API省略非有限概率序列化，保留结构化计数；两owner、同组Worker、完整OFF/health及资源恢复通过。第32行排队作业仍运行中。
- 第11行修正及逐机制审查CPU门禁415项：413通过、2项既有研究测试带理由跳过。提交b60f4637已推送开发分支；未合入main、未改冻结发行物。

## 最新结果与冻结前新增工作

第32行已完成独立开发审查，通过；第11行重测两owner通过（每rank1216次应用/消费/恢复，failed0），原NPU候选与CPU参考差异已用舍入边界样本核实。原件SHA及统计见 input32-proof-review.json、requant11-proof-review.json 和 requant11-arithmetic-diagnostics.json。以上仍不是最终冻结身份的回归。

本次新增工具和元数据的第一轮完整CPU为426项、424通过、2项既有跳过；其后新增Worker观测器的10项针对性CPU测试全通过。当前继续做最终工具整合和实机采集验证，不能把这两轮结果合称最终门禁。详细边界见 effect-raw-implementation.md。

第29行按最新消息后置到当前部分闭环之后；附件存档，不提前改为已覆盖。

采集器接线后的最新完整CPU：430项，428通过，2项既有跳过。下一步是 effect_raw_smoke 的真实Qwen B8无注入控制；尚未宣称EFFECT-RAW全项接线完成或P4冻结。

## 工具一致性契约补充（2026-12-02）

新增契约已原样归档。工具实现第三循环、完整 hidden/logits 与命中位置指纹、8题逐请求效果检查、跨进程审查、逐请求耗时和两入口负例；49项 show 触发说明已补。全部接线与实机尚未完成，P4/P5仍未冻结，不能用旧两循环结果替代。

首轮CLI真实11条命令通过。故障开启后 API prompt_logprobs 触发 norm 第二次 compute_logits 守卫，已按精确源码身份记录不支持，工具采用真实decode评分补充，不放宽产品守卫。事件阶段边界缺陷已修并有CPU反例。完整CPU451项、449通过、2跳过；457个机制及Host/Worker文件与c6d7f450逐字节一致。细节和原件索引见 tool-consistency-contract.md。

## 同 owner 重开修复与第 3 行排期

负责人已批准最小宿主修复。修复前第三循环两个 rank 的 NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT 已有原件；修复后快照 447f8e104e42b88d11cfea0dcccc9d720e07438b4cda4d802878c039165d3cfa 的 18.api_half、22.wrong_row 均通过 A/B/B 三循环：8题×4位置，完整 hidden/logits 和真实命中位置指纹一致，repeat/OFF/health 精确恢复，消费者与资源清零通过。public_core 用时1088.465秒，exit0。独立审查见 owner-reopen-18-review.json 和 owner-reopen-22-review.json。

完整 CPU 458项，456通过、2项既有跳过；CPU/A2共有657文件SHA相同。机制及Host/Worker范围共457文件，仅获准的product_host.py改变，其余456个原字节不变。这个证明替代当前状态下的“457个全不变”说法，历史比较不删除。

第3行新附件的插入位置已记录在 row3-mantissa3-scheduling-20261202.md：当前p1审查后、最终源码冻结前最后一项机制修改。原fp16_round E0保留，新mantissa3_round尚未实现；新快照要重新完整CPU、统一实机回归及跨进程复现。第29行仍后置。所有harness接线和正式资格尚未完成，不将本次两项开发结果视作全项闭环。


## 完整执行范围重新冻结检查点

`730b2e9b…` 未包含 14 个持久变体执行实现，旧 35 项重跑已停止，原件保留并标为冻结范围修正前作废。现已完成 49 项依赖盘点，迁移为 21 个 qwen38 产品模块；旧 652 个产品文件及三个 Native ELF 字节不变。LM-head 的正常 decode 消费守卫误拒已独立修正，未修改引擎失败策略。

源码 `34dc2a39` 的三份 wheel 全新无设备安装通过；最终 CPU 556 项（554 通过、2 跳过）；A2 当前候选 36 项文本入口全部通过；row2 两档及 LM-head 两 owner、三循环原件审查通过。新冻结身份 `ccd0390b6ccbb0497fdf86b6cab12e3ab21924175c06f7a57007bd49957bb225`。

最终回归窗口 `p1-1796215288356886906` 已启动，文本 36 项优先，随后 B8。所有旧身份结果不计入这轮。以 `final-ccd0390b-progress-20261202.md` 及 p4-regression-plan.json 为当前状态；L3/跨进程/cfe/dcat/P5 仍待真实完成。第 29 行保持后置。

## 逐项收尾门禁修订

负责人已明确允许停止 p1-1796215288356886906 并转单循环；停止原件和释放记录已存档。第一轮单循环启动在模型加载前遇到 launcher 导入产品包失败，修正工具延迟导入后，在 p1-1796215668890246130 重启，仅作开发演练。新门禁完整 CPU 564 项（562 通过、2 跳过），673 个产品文件中 671 个逐字节一致，仅改 service_baseline.py、effect_consistency.py；三个 Native 库不变。新冻结前完成三 wheel 和无设备安装检查，最终实测从文本36项重新开始。
