# v1 自主决策日志

## D001 · 2026-12-02 21:33 +08:00 · 全部49项

问题：上一执行单将非致命守卫处理移到 v1.1，新修订版要求纳入 v1、最终统一等价复核。
证据：v1-revised-task-20261202.md，SHA256 548ecc053ebc9c58b1b8b943293dab40213301cb1c2e817398f269d2892f301a.
备选：停止重来；继续当前 R1、并行开发共享边界处理。
选择：继续 R1 当前文本36验收；并行开发按边界类型的 A/B/C 处理，不恢复逐守卫追踪和闭包身份。
理由：现有验收原件仍然有效，统一在最终 RF 的49项单循环中验证行为等价。
重测范围：当前无新增重测；代码变更统一最终等价复核；环境变更仅对应profile，语义修正仅对应机制。失败项在各profile的修复窗口重跑三循环。
发布：当前 R1 = blue-q38-a2-v1-candidate-20261202-r1（源码 b62c2e07，发行记录 114077d8）。不修改旧标签。

## D002 · 2026-12-02 21:33 +08:00 · 开发单循环窗口

问题：停止旧演练并保存已完成原件。
证据：experiments/q38_a2_full_20261201/dev-onecycle-stop-20261202.json；原件索引及 SHA 见该记录。
选择：quant_result_saturation 完成后中断；下一项仅启动，保留部分原件，不记通过。
结果：10项单循环完成、无服务最终收尾，全部仅作开发；44份原件共363704654字节已拉回。容器退出137是本次授权停止，隔离已撤销。
重测范围：无资格可复用，正式49项按R1开始。

## D003 · 2026-12-02T21:34:32+08:00 · 最终复核集合与唯一任务入口

问题：短时间任务调整造成全49等价复核与按发布筛选两种规则并存。
证据：负责人附件 `C:\Users\admin\.codex\attachments\9dbbcc51-0680-48e1-bb72-729f2c7d1fb3\已粘贴的文本.txt`，SHA256 `5dcbc2a26d7d76251419617e912ac1e56ee30ab20e16191761ea6d9bd02f078e`；本次生效文档 SHA256 `799239fe51a7f5066115606496c3612d93ae79226b87f535d40a6d65a110b2bc`。
备选：沿用全49单循环；按通过时发布及实际故障类/部署事实筛选。
选择：采用最新指令；旧发布通过项逐项 RF 单循环兼跨进程，RF直接通过项按类别＋部署选代表；先2–3项试点，覆盖持久与临时站点。
理由：只验证必要的跨发布行为，同时保持跨进程与精确指纹门禁。D001中“RF的49项单循环”由本条取代，原日志不改写。
重测范围：不重置当前49项状态、不停止R1、不新增即时三循环；未知影响先定位。
发布：R1运行快照不变；当前开发改动尚未成为RF。

## D004 · 2026-12-02T21:38:37+08:00 · 守卫兜底、RF候选时机与合并验证

问题：守卫覆盖范围可能阻塞RF，后续profile应减少跨发布复核。
证据：负责人已确认生效任务；附件 `C:\Users\admin\.codex\attachments\c712a64b-a45a-4009-ada0-9d7e6a57ddba\已粘贴的文本.txt`，SHA256 `961f406b2edb5606c1cbf6b7fecc980dfc1e271571336bb86520252048f4161a`。
备选：等待全部边界可续跑后发布并单开强制失败窗口；按证据覆盖A/B，其余C，合并验证并尽早候选。
选择：落实第二种；尚未证明合法返回/全组同步的边界保持原异常与C，不阻塞RF/P5；C拒绝服务要求不豁免。
执行：CPU与强制失败实测通过后加完整安装/Native检查生成RF候选；row2/row14 B之后接已有窗口中的下一项三循环，不另开窗口。
重测范围：R1窗口不变。后续profile用新候选；共享修复形成新候选，最终以最后RF筛选必要等价集合。
发布：当前仍为R1；未声称守卫处理或RF已经通过。

## D005 · 2026-12-02T21:43:22+08:00 · 运行中已收尾项取件和审查

问题：旧取件器只允许整窗结束，并遗漏逐项收尾证书引用的 completed 原件。
选择：新增仅已收尾项的只读取件；必须有哈希证书和三循环依赖，取件前后核对原字节未变化；运行窗口不停止。
证据：`experiments\q38_a2_full_20261201\R1-row14-summary.json`，SHA256 `9f0a936ebeda1dc307b56d010916db31749dc4b7d6139503fcf22e251ba43ca2`；R1 row14三个循环重审通过、负例exit4且两rank资源零。
重测范围：仅采集工具，未改原件和运行代码，不新增NPU重测。逐项状态保留待检查点与RF复核。
发布：仍使用R1源码b62c2e07，本次工具改动尚未成为RF。

## D006 · 2026-12-02T21:50:11+08:00 · 持久区失败控制边界开发验证

问题：底层租约 owner 每 rank 不同；证明不足必须保留首次失败，通过真实恢复判断 B，不能按错误字符串或计数相等判断。
选择：enable 时固定各 rank 的底层 owner/generation；status/disable 的固定控制边界调用原有排空、字节恢复、租约清零和新金丝雀。通过则整组 B 且项为 FAILED；否则 C，保持可信 ingress 关闭，拒绝普通请求、enable 和释放入口。未接线的公共及通信边界仍保留原异常，未声明非致命支持。
证据：固定镜像无设备完整 CPU `experiments/q38_a2_full_20261201/cpu-1796219410838591600.json`，SHA256 `e231865ac8a17c793cf6e816f70154cf1e99e6ca1412f5e9af127bea304bd9f0`，620 项、618 通过、2 跳过；含单 rank、身份漂移、金丝雀失败和仅测试 authority 的一次性证明故障。
备选：统一要求 owner 相同会误拒；吞掉原错误会丢失失败性质，均不采用。
重测范围：开发候选共享路径需 A2 强制失败并入已有下一窗口，RF 最终复核仍按生效任务筛选；不更改 R1 实机快照、不停止当前 36 项。
发布：仅开发提交，不是 RF；不以 CPU 结果声明真实推理已经具备完整的 C HTTP 防护。

## D007 · 2026-12-02T21:54:00+08:00 · row24 命中采集与逐调用效果混淆

问题：R1 row24 三循环收尾失败，报 ACTUAL_HIT_LOCATION_UNPROVEN / HIT_REQUEST_POSITION_COVERAGE_INCOMPLETE；队列已按原协议安全继续 LM-head。
证据：`R1-row24-diagnosis.json`，SHA256 `f1b1a545484062deec8d68bc67ef359c10e0be07c1fb2dc0a63229d8398044e0`。每 rank 首循环 32 次真实改写、消费、恢复，failed=0；标量采集的 6 次分数无变化被工具误作采集失败。原恢复回执 SHA256 `4e0d48ddf85106a14a7e135b7b79e66ab51bd54dfae6157d492858c834c3b9af`，safe_to_continue=true、canary_review=PASSED。
选择：工具保留 score_changed_elements=0 的已写入/消费/恢复命中，只在分数确有变化时记该请求有效果；每请求效果、全调用覆盖、精确指纹、恢复门禁仍保留。CPU 用奇数词表概率为零的真实除法验证：噪声改变而分数不变是合法结果。
备选：把缺失记录补成成功、或要求机制改成每次分数必变，均不采用。旧标量原件未保留六次完整命中，不能补造。
重测范围：仅 row24 三循环，在下一修复窗口与守卫强制失败测试合并；其他 R1 项保持运行和既有证据。固定镜像相关 26 项 CPU 通过，记录 `cpu-1796219622978722600.json`。
发布：只改采集工具及审查器，不改采样机制、不热更新 R1；后续候选再纳入。

## D008 · 2026-12-02 · 强制恢复并入既有文本修复窗口

选择：为既有 full_text 增加显式 `--forced-recovery-before`，仅允许 row2_faulty_requant 或 row14_int8_token_post；不另开专用测试窗口，不影响 R1。真实 rank1 消费后触发一次证明不足，经标准恢复后，紧接着执行原计划项三循环，原件 SHA 与 Worker 身份一致才记这条续跑证明通过。下一项失败不能改借更后面的成功项。
证据：固定镜像 CPU `cpu-1796219851244516700.json`，34 项通过；A2 尚待文本修复窗口，不将 CPU 当作强制失败实机结果。
LM-head R1 三循环已独立重审通过，非目标词表 rank 有真实调用但零写入；完整记录见 `R1-row12-summary.json`。其他 R1 项继续运行。

## D009 · 2026-12-02 · 最终发布链与请求完成边界

选择：L3 增加显式 release_chain，不改旧原件身份；逐项重审原发布三循环、负例和恢复，再与 RF 新进程完整指纹衔接。仅已在 RF 通过的项可用同类同部署代表。最终 census 必须属于 RF，不能借旧 census。
持久区增加可信 request 上下文：实际请求退出在途集合后才做全 rank 恢复；C 拒绝后续请求，原请求异常不被控制异常遮蔽。
验证：`cpu-1796220261971363900.json`，SHA256 `f505a1bc720bbcb0cb2f5a3336207200b1fd79a20b5a4423748b35990b4a3338`；固定镜像完整 CPU 631 项，629 通过、2 个既有带理由跳过。测试所用源码与当前代码逐字节一致。另有相关 60 项 CPU 通过。
范围：R1 不热改；此提交尚不是 RF，不以 CPU 结果代替 A2 强制失败或最终等价复核。row2_param_perturb 的 R1 原件已通过独立审查，见对应 summary。

## D010 · 2026-12-02T22:13:13+08:00 · 断连隔离与本次恢复证明

问题：HTTP 断连不证明设备读取完成；历史 B 不能证明下一请求，C 不能由轮询自动解除。
选择：提交前参数拒绝维持控制面拒绝；提交后异常只接受本次新产生的标准恢复证明，否则锁存 C 并关闭可信 ingress。保留首个推理异常及排空附加诊断。
验证：固定镜像完整 CPU `cpu-1796220784482365400.json`，SHA256 `02220658cf5adcf6f2fa2ac49c56f5d7673d93bf1c22d2b1f2a66df94e6626a9`，634 项，632 通过、2 个既有带理由跳过；测试源码与本次提交逐字节核对。另有相关 22 项本地测试通过。
重测范围：持久宿主共享边界，随下一修复窗口进行 A2 强制失败验证；R1 快照与已收尾原件保持不变，最终按发布等价链复核。
发布：修复进入新的开发候选；R2 标签不覆盖，未取得 A2 强制失败结果前不称为 RF。

## D011 · 2026-12-02T22:18:03+08:00 · 保留逐 rank 能力原文

问题：旧效果原件保存了能力摘要 SHA，却未保存完整 range 返回体，最终部署事实不能假装已经直接观测。
选择：采集器保存既有 capabilities 调用的两个原始返回体，不增加 RPC，不改产品；旧原件不追写。R1 持久文本环境记为草稿，range 明确标注按当次源码推导，vLLM 的完整 distribution 版本与 Worker 版本分列。
证据：`R1-persistent-profile-facts.json`；相关固定镜像 CPU `cpu-1796221007767903100.json`，32 项全部通过，SHA256 `47da68c8e3584d3d3ef77b37081a152dd391972902f0ababe4ad4369e64d5257`。
重测范围：新增后续采集字段，不改变旧验收/效果指纹；产品仍为 R3 实现身份，不重跑已经收尾项。

## D012 · 2026-12-02T22:21:15+08:00 · 首六项分段收尾

R1 的 row14_int8_token_post、row2_faulty_requant、row40_in_block、row12_lm_head_weight、row2_param_perturb、3.act_fn_output_mantissa3_round 三循环及第6项分段检查点独立审查通过。检查点 SHA256 `f3369d8a18a01a3e9dd03c3da20e9a8915d9627931769f39e0611cdbaadae1ff`，审查见 `R1-checkpoint6-review.json`。
这六项按检查点保护，不因后续单项失败自动重跑；仍需 RF 等价及 L3/P5。row24 仍为工具修复后待三循环，不计入这六项。
离线效果汇总发现 answer_review 为结构化对象，旧工具按整个对象字符串计数；现改按 label 汇总，5 项 CPU 测试通过，仅重新计算派生报告，不改原件或产品。

## D013 · 2026-12-02T22:25:35+08:00 · 队列任务恢复现场

依据：`experiments/q38_a2_full_20261201/resume-20261202-222533-review.json`，SHA256 `88940d932268f179140fbcb40e26308513b6489e08bc300e1bb668fe0ca2d138`；附件原文已保存为 `v1-queue-task-20261202.txt`，以生效任务为准，无新增冲突。
发现：R1 容器和控制器仍活跃，卡2/5隔离 start 存在而无 end，窗口没有 summary/exit，属于正在运行而非异常中断。首六项检查点已通过，第8个排队项 module_input_gain 正在执行。
选择：不另开窗口、不重置已审查项；继续监控原 R1，结束后收取原件与隔离结束证据，修复 row24 并合并强制失败；按文本、B8、8K、视觉、tokens16 顺序推进到 P5。
新增队列纪律：同项同根因至多修3次；未通过项诚实关闭；超过10项关闭或第5节其他停机条件才提请负责人。

## D014 · 2026-12-02 · 合并强制 A/B/C 与修复窗口

选择：下一原计划文本修复窗口先运行 row2 消费后单 rank B、row14 写前全 rank A及消费后单 rank B，再执行原计划失败项三循环。全部使用同组 Worker；不能借后续另一项成功替换紧接项。正常项和服务收尾后才做 C，真实金丝雀仍执行，仅测试回调扣留证明；C 后 readiness/普通推理503、新 enable4、后端不得再接收请求，随后结束服务。
范围：只改测试工具和 CPU fixture；R3 产品实现、机制与运行中 R1 均不改。HTTP 防护证明仅覆盖实际走可信 ingress 的私有后端部署。未接通边界不冒充 A/B。
验证：固定镜像 cpu-1796222465655212600.json，SHA256 `c744b5408cafceb41c4f7cf943186721cd9a112af9d445c23fc92f6c22346063`，33 项通过；新增 fixture 已正确清理授权 mock，前一次3项初始化失败的 CPU 记录保留，不计通过。A2 强制失败仍待窗口实测。
另：module_input_gain 三循环独立审查通过，669.962秒；证据见 R1-module-input-summary.json，仍待 RF/L3/P5。

## D015 · 2026-12-02 · 可迁移原件定位及 L3 验收侧实证

问题：不同窗口的原件均含 /evidence/service-baseline.json 等容器绝对路径；跨窗口等价链不能只按 basename 选取，也不能改写原件 JSON。
选择：离线审查器支持显式 base 下 originals/<SHA256>，重新验证文件 SHA；不同窗口同名原件用各自 SHA 精确区分。无内容地址原件时保留既有路径规则，损坏或缺失仍拒绝。只改 dcatpfi_tools/service_baseline.py，不改 Host/Worker、机制或原件，不放宽指纹。
验证：固定镜像完整 CPU cpu-1796222775544219200.json，SHA256 `521ee1d43e833d3a7486dd850b4a31546d3a29fa6244d4f8d89de48a8169e6ce`，640项（638通过、2跳过）；实际 module_input_gain 三循环原件已生成可迁移验收侧记录，并通过既有 verify_evidence(_acceptance_only=True)，304个真实目标，见 R1-module-input-acceptance-bundle-review.json。仍没有 RF 链，不登记正式通过。
发布：下个候选纳入离线审查修复；R1 不热改，既有三循环不重跑，最终统一 RF 复核。MLP 输出三循环也已审查通过，244.181秒。

## D016 · 2026-12-02 · R4 候选与最终 wheel 用户路径准备

R4 源码6190a004，发行3d16fdaa，标签 blue-q38-a2-v1-candidate-20261202-r4 已推送并核对；三wheel安装检查476个源码文件，14个持久provider独立导入，Native不变。仍待强制失败A2，不称RF。

发现最终dcat冒烟旧工具使用源码路径，不能证明RF wheel实际运行。现只改测试启动器：显式 --installed-candidate 校验发行commit、三个wheel及制品SHA；容器安装至 /opt/dcat-rf 并核对全部安装文件；宿主与逐rank Worker必须证明实际导入源自该安装目录，console脚本使用安装产物。--dcat-smoke并入文本或B8既有窗口，涵盖重复开启/清理拒绝；不新增产品路由。固定镜像相关CPU27项通过，记录 cpu-1796223305312327800.json，SHA256 `9eebe87e4309ead8eba61ce5449ebb1ba38cb7669a3f63d0ea6de5a56159a144`。A2安装包用户路径仍待RF窗口，不把此CPU检查当实机完成。

验收侧链的派生文件也改用内容地址引用，便于多项合并时保持同名census/admission原件各自独立。LM-head实际原件已通过归属门禁，不把非词表rank零写入误判失败；派生记录仍为PENDING_REVIEW。

## D017 · 2026-12-02 · 恢复核对与八项验收侧归档

恢复核对：R1 原窗口 p1-1796218137484134859 的容器 beae2e911fd7 仍存活，隔离只有 start，无 summary 或 exit；继续原窗口，不另开服务。quant_result_saturation 已完成首循环标量采集并进入后续循环，尚未收尾。

八项已审查三循环均已生成内容地址原件和验收侧 L3 记录，逐项执行现有 verify_evidence(_acceptance_only=True) 通过；索引 R1-eight-acceptance-bundle-index.json，SHA256 `8bd58539c7d87c2f3971b7df9ae48e8ddd736eff71e1434e71858c5f9e2e8290`。实际目标由命中原件提取，离线效果已生成；所有记录仍 qualification_granted=false，不能替代 RF 等价和跨进程。已通过项不重置，row24 仍待工具修复后三循环。

## D018 · 2026-12-02 · RF 证据链打包门禁准备

新增 final_release_bundle.py，仅拼接已审查三循环与该项自己的新进程单循环；保留全部原件字节，RF census 从 RF 实际命中提取，并重新调用现有 verify_evidence 完整门禁。环境、语义审查、目标、指纹、同进程复用或 SHA 有问题均拒绝。工具输出仍非正式登记，需后续 L3。

固定镜像相关 CPU 19 项通过：cpu-1796224275771359100.json，SHA256 `a55f1a96f10f121dfd98f324b8661d3d6b8cfe34e79617df973bac122499c4dc`。本地初次 fixture 的进程身份格式错误已纠正为现有 proc:boot:pid:start 格式，未放宽进程门禁。产品实现与 R4 一致；没有新发布或 A2 复核完成声明。R1 饱和变体后续循环仍在运行。

## D019 · 2026-12-02 · 普通宿主 C 状态安全兜底

问题：持久宿主已有 C 的 HTTP/请求拒绝，但普通 ProductClient 的 Worker 失联及无法证明恢复路径没有锁存 recovery_required，无法满足生效任务§4“不豁免 C 的对外隔离”。
选择：新增 product_quarantine.py，在普通宿主保留首次请求/模型状态/恢复异常；提供可信 request、readiness、failure_audit，C 后拒绝新的普通请求及 enable/disable/detach，不在模型中补返回值、不重放算子。后端必须私有，宿主必须把真实提交包在 request 内；未接通的 hook 仍可能使引擎退出，此改动不宣称18或Native20具有A/B。失败审计的资源数量保持未知，只有实际Worker审计能证明零。

控制面不纳入 A/B/C：完整 CPU 初跑发现 enable 回滚失败后原有可重试 disable 被新门禁阻断，现明确保留 _enable_failure_pending 控制清理路径，重跑完整门禁。首次失败记录保留，不改为通过。

实机范围：普通 C 的真实 HTTP 防护合入后续原计划 B8 正式三循环及服务收尾之后，然后结束该服务；持久 A/B/C 继续合并文本修复窗口。当前 R1 快照不改、已收尾项不立即重跑，最终 RF 按精确等价链复核。正常变换、数值参数与选点不变；新宿主代码须形成后续候选并通过安装和A2门禁。

D019 验证：固定镜像完整CPU cpu-1796224927223488100.json，SHA256 `4fe02e1d32814a168e845c2ae72fc3795a95c29ace350ec090f083c3014d5863`，655项（653通过、2个既有跳过），116.147秒。含真实本地HTTP的普通/持久C防护、单rank故障、控制回滚重试以及正常重开。此前一项控制回滚回归失败的记录同样保留。A2尚待，不提前称RF。

## D020 · 2026-12-02 · R5候选安装与字节核对

R5源码9aaca29d，680个产品文件、555个安装文件纳入清单，实现SHA `2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。R4至R5只新增/修改普通宿主C隔离两文件，其余678文件及Native一致；完整CPU655项、无设备安装通过。发行说明 release-9aaca29d-note.md。仍待A2强制失败，不能称RF；下一文本修复窗口使用R5，原R1保持不变。

D020 工具补充：普通C强制失败现在还须核对两个rank的同一蓝区测试authority，未授权/缺rank/黄区authority在提交后端前拒绝。固定镜像相关23项通过，cpu-1796225280900834500.json，SHA256 `ae4e5f30308a661d0910a0d47a153359e8ee4508f62e7308ea0ba2a0cca2df89`。仅测试工具修改，R5产品身份不变，原窗口不热改。

## D021 · 2026-12-02T23:43:00+08:00 · 第九项收尾与恢复核对

实际核对原窗口容器仍存活、没有 summary/exit、隔离仅 start；当前执行 10.qmm_pertoken_scale_gain。不启动第二窗口，不重置已收尾项。
external.quant_result_saturation 三循环独立审查通过，3575.903秒。两rank各循环 applied/consumed/restored 为19456、9728、9728，failed均0；真实消费者、区域恢复、资源清零、精确金丝雀及缺许可负例通过。原件索引和审查见 R1-saturation-summary.json；验收侧内容地址链再次通过既有门禁，304个真实目标。仍非RF资格。
离线同前缀强制decode的平均ΔNLL=1.2835607566、PPL比=3.6094693123；数值有限，首token分歧在位置1。耗时只记录；不加效果分级。下一修复窗口仍使用R5，合并持久A/B/C实测。

## D022 · 2026-12-02 · 强制恢复后继项回执格式修复

预检查发现测试工具把三循环错误写成scopes长度3；实际产品原件为两个owner的scopes加reopen_scope。修正forced_recovery_check.finish，核对两owner加B重开、各循环真实Worker身份一致、完整SHA和既有consistency PASSED。新增缺重开、错误owner、仅原件内部Worker变更负例。不是产品缺陷，不改变R5实现或当前R1。
固定镜像相关CPU18项通过，原件cpu-1796226286450153300.json，SHA256 `135e6d76afdf11bd3d870f3abf4e3d14ec022112b82e03e461e630820e7eb22f`。强制A2仍待原计划修复窗口，不用CPU冒充实机。

## D023 · 2026-12-02 · 九项实际环境事实接入最终复核准备

profile_environment.py 将两rank配置、实际Worker版本、模型制品SHA、卡2/5驱动固件及镜像元数据逐项核对；缺rank、模型/软件/部署漂移均拒绝，不补默认值。R1旧回执缺capability完整body，范围仅按当次源码推导并明确标注SOURCE_INFERENCE_NOT_RUNTIME_OBSERVED；四个源文件的当前字节与R1清单SHA完全一致，不能跨用到其他profile。RF须用新的实测capability对照。
九项真实原件已生成环境记录，索引R1-nine-environment-index.json SHA256 `3157edd30ea3bc60309436ecccb73070d3190b533a70ec98498431a9b8f9e8fd`；它们仍不授予资格或代表RF完成。vLLM镜像distribution版本与运行时简写分别保留，不改写原观测。
固定镜像相关CPU19项通过，cpu-1796226709788990100.json SHA256 `6dfd9ce9cde9d193a3b5c4e4c6674b7f623e2ba2cebda4faca08cd69dbaf0c5c`。仅工具/派生记录，不改变产品候选或运行中R1。

## D024 · 2026-12-02 · R1至R5逐项影响审查

已核对R1/R5产品清单：674→680个文件，19个新增或变化，661个共有文件逐字节一致，Native全部一致。变化覆盖离线证据链、普通宿主C隔离、持久区写入账本与真实返回后证明边界；四个持久provider文件并非逐字节不变，因此明确逐项列入影响，不笼统宣称机制文件全不变。
49项影响表见R1-R5-impact-review.json，SHA256 `b61cc28e7c925802ba0191f5d30b78484f201925de4e84f689f95ef7987e56be`。静态审查判断正常变换与选点意图不变，但失败路径发生变化；不能替代A2强制失败和RF精确指纹。已收尾R1项不立即重跑，按生效任务最后逐项RF新进程单循环。

## D025 · 2026-12-03 · 历史CPU原件归档与任务SHA一致性

补提交此前保留的三份开发CPU原件（61、20、632项），逐文件SHA见historical-cpu-record-index-20261203.json；它们只对应各自源码映射，不代替R5完整门禁或RF实机。修正计划中重复的controlling_task_sha256，使其与controlling_task.sha256及现行任务文件字节一致。没有改变49项状态、产品、运行中的窗口或任何原件。

## D026 · 2026-12-03 · RF代表项合并和B8缺许可负例准备

final_release_bundle.representative只接受RF上三循环已通过的同类、同精确部署身份项，保留本项自己的目标、三循环及负例原件；代表项只提供跨进程证明。旧发布项、异环境、不同部署摘要均不能借用。不同机制的CPU夹具确认本项目标不会被代表项替换。产品登记门禁未改。
B8预检发现原来的非串行金丝雀拒绝不能当缺许可证明。工具现在先保留该负例，再用合法串行金丝雀单独测缺许可，两rank必须明确返回ORDINARY_ROUTE_NOT_ACCEPTED_FOR_DEPLOYMENT，回滚审计全零、正常推理仍成功。后续正式B8窗口执行，不给当前R1加调用。
固定镜像CPU cpu-1796227710977671400.json：19项通过，SHA256 `e1c0c9127c8058ddfea9a3e964d633c5470e07c7c709c573afe8089824e8f9bc`。
固定镜像CPU cpu-1796227851313799700.json：22项通过，SHA256 `184082c5410eec77d881af7fe42fef83691e559348bfb4577276a12f78d9f8af`。
两项均为工具准备，R5实现不变，不能替代后续A2或RF实测。

## D027 · 2026-12-03 · 恢复现场与九项效果/census汇总

只读核对容器beae2e911fd7与控制器1280764仍存活；原窗口没有退出、summary或隔离end。report.json的SHA仍为826d133fe907dede713d3de959d950d4b04881b847b23035254d44b87fb0d316，9项已收尾，row24待修复，10.qmm_pertoken_scale_gain仍运行。恢复快照R1-recovery-D027.json保留逐项状态；不另开窗口。

九项离线效果和实际目标汇总R1-nine-effects-census.json，SHA256 `b7c4180adc5a36de622466607982a78526ad04b1a7d2e1bf362a58bb755d98bb`，共771条机制—目标记录。逐项关联验收原件、独立审查及环境，保留非有限值的指标不可用原因；仍为RF待复核，不能当正式L3/P5。初次汇总因早期摘要的不同字段封装拒绝，未产出文件；核对原结构后读取原始summary字段，未修改原件或门禁。

恢复检查工具发现persistent_census.json实际为逐rank列表，旧inspect_run误按字典读取。只修只读摘要对该文件形状的处理，已对正在运行的真实原件重跑成功；产品、采集器和运行快照均不变。继续监控原文本窗口，结束后仅补失败项并合并强制恢复实测。

## D028 · 2026-12-03 · B8与8K环境原件字段补齐

下一窗口预检查发现专用B8/8K报告虽有actual_deployment_by_rank，但不具备共享文本报告的profile/configured_mechanisms完整关联。两类测试工具现在显式记录profile、机制及verify_source得到的实现身份；环境审查器接受原有逐rank实测字段名，但仍要求所有身份关联、两个rank及capability范围一致，字段缺失不补默认值。补四种身份缺失/缺rank负例。

固定镜像相关CPU22项通过，cpu-1796228529394126500.json，SHA256 `e2ec74f788e7d897cd6e3825d7e4d84b0050e3796e3c69b03591fb7a7e1523a1`。只改工具与测试，不改变产品或R5实现SHA；原R1不停、不热改。B8/8K实机仍按队列顺序执行。

## D029 · 2026-12-03 · 专用profile离线收尾与负例原件支持

原summarize_closed_item只读共享文本的mechanisms列表，不能审查B8/8K独立报告。现按实际报告形状分别读取，不伪造共享报告；B8必须保留并核对独立的product_batch_canary_negative.json，分别证明非串行前置拒绝和两rank真正缺许可拒绝、审计全零，并复核单请求不注入。8K复用既有短请求阈值负例检查。缺完整三循环、服务收尾或任何既有一致性证明仍拒绝；未记录的耗时为null，不填0。

补充负例原件进入内容地址归档和admission引用。相关CPU27项通过，cpu-1796228895108209800.json SHA256 `052d4afb45899dd067db5ea86b2f82fc1603ed9abaa52f8494a05713078de803`。仅离线工具/测试，产品R5和实机R1不变；不声称B8/8K已验收。

## D030 · 2026-12-03 · 第十项三循环独立审查通过

10.qmm_pertoken_scale_gain已收尾，3466.848秒；原窗口进入11.faulty_requant_half。保持原R1快照，未新增窗口。第10行完整原件独立审查PASSED，两owner A/B/B重开，同组Worker；两rank各循环applied/consumed/restored为19456、9728、9728，failed均0。缺许可负例、真实消费者、区域字节恢复、资源归零及完整指纹/金丝雀通过。

审查与原件SHA索引见R1-row10-summary.json和evidence/R1-row10-closed/sources.json，验收侧内容地址门禁再次通过，304个实际目标；环境记录由两rank原件生成。离线平均ΔNLL=10.1000618167、PPL比=24344.5142764，logits有限、首token分歧在位置0，8题均为截断待人工判题；不依据4token截断给错误率或E1–E4等级。正式资格仍等待RF链与L3，更新计划只记R1_THREE_CYCLES_REVIEWED。

## D031 · 2026-12-03 · 续跑命令与原件恢复索引

补入v1-resume-commands.md，将已有工具的恢复、失败项修复及最终复核顺序集中列出；不会自动启动或改变窗口。R1-ten-collection-index.json保存前十项原件的远端文件名、字节数、SHA与本地短名对应，SHA256 `1d7eab764e331740de8590ac015df27c1fe2b6466c15606e5933fcbfd2aad0e1`。大型原件仍只留本地/124，以索引提交；旧索引和记录均不覆盖。没有增加资格声明或新的产品代码。

## D032 · 2026-12-03 · 41行组合范围台账准备

按当前49项计划和元数据逐行核对：31个库行具有计划变体，10行位于本次49项之外（1、4、5、8、13、25、29、33、34、36）。范围外行继承本组合spec-matrix的配置/不执行/暂缓决定，不借用旧A3全局台账；29按最新决定覆盖为v1后置。范围外10行不是49项的“v1关闭”，不用于触发超过10项关闭的停机规则。

中间台账v1-ledger-scope-D032.json SHA256 `f738070e6a879cb2cbf608fd404f50e97d05289f0b506a14d41dac04469f040c`，每行保留原文来源SHA、资格边界和当前计划的规范机制名，验证41行完整且49机制无缺漏；正式通过数仍0。最终必须按实际RF/L3结果重新生成，不把中间态当P5。另已核对本轮12个JSON的工作树字节与Git对象一致，避免换行转换破坏SHA。

## D033 · 2026-12-03 · dcat收尾审计补齐四项资源与rank集合

审查最终wheel冒烟工具发现，普通收尾只检查leases/owners，未要求bindings/wrappers以及完整rank集合，可能让工具误报audit=0。仅修dcat_smoke验证：两rank必须齐全，四项资源均为实际整数0；只读入口还必须未安装许可。缺rank、重复rank、缺字段、残留binding/wrapper均拒绝。修正CPU夹具以提供完整审计，而非用默认值填缺字段。

固定镜像CPU9项通过，cpu-1796232128736299800.json SHA256 `b2b30db0ccead48ddb932408ec9d5f5399e9fc72e0b2a7baa9275ab408d93993`，包含真实Unix CLI传输和安装来源检查。R5产品与当前R1不变；A2安装wheel冒烟仍待后续窗口。该工具的acceptance-only记录不冒充免许可正式登记。

## D034 · 恢复现场、第十一/十二项及检查点12

恢复快照R1-recovery-D034.json确认原R1容器与控制器仍存活、没有exit/summary/隔离end，不另开窗口。快照SHA256 `f6ce84c86d67cee36ef9330d85aa71d5d621db4f2f1c5ef18dbd68642be02978`。原件路径初次使用了不正确的external前缀，收集工具拒绝且未生成审查结果；查实际报告引用后改用effect_row14_int8_head_post.json，没有改远端原件或门禁。

11.faulty_requant_half三循环独立审查通过，3505.916秒，304个实际目标；两个rank applied/consumed/restored均为19456、9728、9728，failed=0。external.row14_int8_head_post三循环通过，268.070秒，16个目标。两项消费者、字节恢复、资源清零、金丝雀和缺许可负例均由原件审查，仍待RF链。离线ΔNLL分别7.550032与0.097673，PPL比分别1900.8036与1.10260；无E1–E4分级，也不把截断答案自动判错。

第12项分段检查点逐一复核12项通过，原件SHA `bafeb8ba672ce00e9e8f677e6d5f8b937a5018b80a35a3ace7453672336e0e5e`，审查见R1-checkpoint12-review.json（SHA `d6c534916854078b5ddd035997147ec7d6f7751dce34d5ca9c3633f4fc7672f4`）。完整文件映射见R1-twelve-collection-index.json（SHA `e6f25c8e05b1ea9b22acdf670713a98f31374cee026ccf2c25629b949584d1ee`）。保留首6项旧检查点及所有旧原件，继续文本剩余项。

## D035 · 后续窗口完整CPU门禁

当前工具与产品在固定镜像执行669项CPU检查，667通过、2个既有跳过，116.930秒。原件cpu-1796233436340898600.json SHA `1427d130afa4dd40eae2c3766b6de25678e9fe52c2be5a0c76ba36ff20a4f342`，逐个核对记录中的源码SHA与当前文件一致。680个产品文件和Native形成的实现SHA仍为R5的2c4d0c83…，没有生成新产品身份，也没有热改R1。核对记录R5-latest-cpu-preflight-D035.json。强制失败A2仍须合并文本修复窗口验证，CPU成功不代替实机。

## D036 · 第十三项KV FP8 token收尾

external.row14_fp8_token_post三循环原件审查通过，271.656秒；16个目标，两rank applied/consumed/restored分别1024、512、512，failed=0。ΔNLL=0.07865724，PPL比1.08183345，首token分歧位置1；不以有限性代替效果，也不把4token截断判为答案错误。便携包初次生成碰到Windows路径过长，保留失败目录；采用较短的R1-kv-fp8tok-bundle目录对同一原件重新归档并通过现有门禁，没有重采、修改原件或改产品。

汇总R1-row14-fp8-token-post-summary.json SHA `b50080a308f3156c271f7a0b07134950bf27e9e6934c2b3cb10449d50ee910cf`；完整索引R1-row14-fp8-token-post-originals-index.json SHA `24d0847e39c49cdad2c359852a5df06bfab265d281d77d88c026ed6bf8f1011d`。仍为R1验收侧通过、RF和正式L3待完成。

## D037 · 第十四项KV FP8 head独立审查

external.row14_fp8_head_post三循环原件与便携证据门禁通过，276.502秒；16个目标，两rank applied/consumed/restored分别1024、512、512，failed=0。两个owner与同Worker重开、消费者、字节恢复、资源零和精确金丝雀均通过。ΔNLL=0.10020804、PPL比1.10540086、首token分歧位置1。汇总R1-kv-fp8head-summary.json SHA `1d15495124ad39d4e2d563ce058e3c705ed629a01378aaf017b71bd7e3ee3627`。仍待RF最终链，不改变正式资格。实机继续pre_rope四个已批准饱和变体。

## D038 · 新收尾项审查与续跑

external.row14_int8_token_pre_saturating：三循环独立审查及便携证据门禁通过；289.653秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.057800869302853865，PPL比=1.0595039949334786，非有限数=0。汇总R1-kv-i8tokpre-summary.json SHA `875c3b2dfeb12cec1eb0cf47479efddd861f2065cc1af5ab53d3e97ee9cd4d67`；原件索引SHA `2c578eca7d8eed1e9dfa3438760284a9e0cd0b8016417a35c219f8995b423d17`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D039 · 新收尾项审查与续跑

external.row14_int8_head_pre_saturating：三循环独立审查及便携证据门禁通过；286.973秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.1482023767280587，PPL比=1.159747578535386，非有限数=0。汇总R1-kv-i8headpre-summary.json SHA `3cb7d8299686ac78509c511a976323afc81dfea45292a6da3246519717ce5928`；原件索引SHA `3d3cf0c957d9536bc6caee63b5ea98da3a44714a5215d8777ed2ff6ebc0d1424`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D040 · 新收尾项审查与续跑

external.row14_fp8_token_pre_saturating：三循环独立审查及便携证据门禁通过；292.904秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.06975587974291819，PPL比=1.0722463922365877，非有限数=0。汇总R1-kv-f8tokpre-summary.json SHA `a4176cb95837c057ae27682254e64bb5b57548ad1f6c809acaea0ed5d9571fba`；原件索引SHA `bbbe6f622ecdd8bb65930a9a1d6e5354be49d875d776877aa965895d9b869591`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D041 · 新收尾项审查与续跑

external.row14_fp8_head_pre_saturating：三循环独立审查及便携证据门禁通过；287.183秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.047435780873609064，PPL比=1.0485788601406687，非有限数=0。汇总R1-kv-f8headpre-summary.json SHA `7f32ae33854541a906c0c99c38072623240b85d100972be72f95a69212a2682c`；原件索引SHA `49cd07ca0f98566e933eacfa887887ec2d79724e2d4370eb6db94464c6a31b0f`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D042 · 检查点18与十八项原件关联

检查点18的完整原件SHA `84426c5f5a3fa54c2feb1df480a481ac4f3879c4fb43f62cc76adaa736bc0b1a`，727174字节。逐项执行现有verify_checkpoint，18项均通过；审查R1-checkpoint18-review.json SHA `e525958e3c0f5bd1dee75b05eb2163b5ed9e226ea05edcabeb0407af2157b701`。原件映射R1-collection-18-index.json SHA `b14cecd460424f2916de6e2a3e20722b8178ebaacc95c97db4bf15d821918daf`。

初次读取时检查点尚未落盘，未生成通过记录；落盘后发现早期摘要的文件引用字段形状不同，改用已归档R1-twelve-collection-index的真实映射并逐一验证SHA，再复核原件。未补默认值、修改标量原件、修改产品或放宽门禁。计划统一R1_review当前引用并更新18项保护检查点，历史检查点6/12和原件保留。仍只记验收侧通过，RF及L3待完成。

## D043 · 十八项离线效果与实际目标汇总

R1-eighteen-effects-census.json 汇总18项、1491条机制—实际目标记录，SHA `ec17408864d76f552792526a3a110c02fe7312aab37c9f1fe7921a3f71ab07d5`。逐项核对原汇总、内容地址验收记录、census和效果原件SHA；早期row10使用相对对象路径及summary封装，按实际结构读取，不制造缺字段或修改原件。保留R1-nine-effects-census.json历史文件。

这是阶段产物，剩余31项尚无本轮完整审查，全部正式资格仍待RF/L3。效果含ΔNLL、PPL比、KL/JS、完整指纹变化及非有限说明，不以截断文本自动认定答案错误，不分E1–E4。

## D044 · alias首个decode旧字节波动，不放宽指纹

15.alias_detach三循环失败，hidden/logits完整指纹不同，命中指纹相同；独立重审原件复现失败。三次恢复审查全部PASSED，故障调用的failed计数为0，原窗口安全继续18.api_half，不影响检查点18。诊断R1-alias-diagnosis.json SHA `c27239a86af9e43c20fdbde8a1ce21c564877bc4849fb85e0a4dbc18614c5409`。

同一首请求、两rank、同一层3、首decode（call_serial17/generation_position1）：三循环prefix相同，真实writer的intended SHA一致，但未被写入的base原始SHA各异，消费者SHA及该位置logits随之不同；prefill logits一致。源码torch.empty只登记自然分配，写入重定向到clone并保持base不变。因而不是审查器误报，也不是恢复残留的证据；差异来自故障刻意保留的未初始化输出字节。

自主处理：不清零base、不重放快照、不把decode排除、不放宽指纹。修复窗口合并row24及alias一次不改机制的确认；如再次出现同源差异，按v1无法满足确定性契约关闭alias并保留后续设计计划，不让它阻塞其他项或P5。尚未直接登记关闭或通过。

## D045 · 新收尾项审查与续跑

18.api_half：三循环独立审查及便携证据门禁通过；324.358秒，实际目标161。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":10304,"attempted":10304,"changed":10298,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}},{"rank":1,"counts":{"applied":10304,"attempted":10304,"changed":10298,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5149,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5149,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5149,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5149,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]}]`。

离线ΔNLL=0.09138126051695258，PPL比=1.0956866676996522，非有限数=0。汇总R1-api18-summary.json SHA `6d6226a915a36404d91fc7fac5bc6fa74a3aa2a063513f86270709927329a7d8`；原件索引SHA `f1e8b7c2c351cd36404426159cfa56e63a43b0c142f8df236742df0340de60f0`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D046 · 新收尾项审查与续跑

external.row19_bf16_reverse_splitk：三循环独立审查及便携证据门禁通过；171.98秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":64,"attempted":64,"changed":26,"consumed":64,"eligible":64,"failed":0,"observed":64,"restored":64}},{"rank":1,"counts":{"applied":64,"attempted":64,"changed":30,"consumed":64,"eligible":64,"failed":0,"observed":64,"restored":64}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":13,"consumed":32,"eligible":32,"failed":0,"observed":32,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":15,"consumed":32,"eligible":32,"failed":0,"observed":32,"restored":32}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":13,"consumed":32,"eligible":32,"failed":0,"observed":32,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":15,"consumed":32,"eligible":32,"failed":0,"observed":32,"restored":32}}]}]`。

离线ΔNLL=2.8514186860045983e-07，PPL比=1.0000002851419092，非有限数=0。汇总R1-rev19-summary.json SHA `b398c4b08ff8c02e00e22c0dabb42164173ca7f3ac4f17dc8e2ee1558db4e004`；原件索引SHA `5142f4a7801b5b6f5bcd4d2b0dda61e6e5e5aa1e0cc9c12cf57f684ab0313cf9`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D047 · RF按精确部署分组与当前工具CPU门禁

新增离线final_run_plan.py，在现有计划器之前按部署SHA及是否RF验收分区；不同部署不能借代表，旧发布逐项复核也不能代替RF验收项自己的代表。6个针对性测试通过；完整固定镜像CPU675项，673通过、2个既有理由跳过，116.985秒。原件cpu-1796236550407241100.json SHA `5e341b2307bd5c7aa54f7c49676fd5b96ec4b13e30a1536ca2281fc5fea1499b`。核对全部CPU源码和R5的680个产品文件；产品实现未改，R1不热改。

以已审查20项原件实际跑计划：20项均属旧发布，保留20次独立复核，9组；这只是R5作为未来RF时的局部计划，不是RF声明。计划SHA `3007e9575adec97f9039d3cb408f41ff58a712f1b9fa5784922fe4c501136596`。初次输入把row10内容地址目录当成bundle根目录，已按acceptance-record逐字节核对修正为inputs-r2；旧输入保留，不改原件，不重跑NPU。

## D048 · 新收尾项审查与续跑

20.buffer_substitute：三循环独立审查及便携证据门禁通过；403.714秒，实际目标304。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}},{"rank":1,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]}]`。

离线ΔNLL=0.13944325656705536，PPL比=1.1496335697118487，非有限数=0。汇总R1-native20-summary.json SHA `e9c0e32676447173116f50780932569e0ae56401270e50f973e5433f9d8ecc49`；原件索引SHA `e9e7b9402fb2a2b1165df775fa0dd5990b31c2954477c3a76551623e72544473`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D049 · 新收尾项审查与续跑

external.row21_param_perturb：三循环独立审查及便携证据门禁通过；175.894秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}},{"rank":1,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}},{"rank":1,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}},{"rank":1,"counts":{"applied":1,"attempted":1,"changed":1,"consumed":1,"eligible":1,"failed":0,"observed":1,"restored":1}}]}]`。

离线ΔNLL=0.0102998190448879，PPL比=1.0103530447625313，非有限数=0。汇总R1-scale21-summary.json SHA `507a83c6e3ce40d3fad447eb6b97271e7e33da82d307ed572629d80f2b169276`；原件索引SHA `e7a2449a8c0e5d65e735050fd32cef5a7af3589efc9aa3fdb48f719d85382f84`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D050 · 新收尾项审查与续跑

22.wrong_row：三循环独立审查及便携证据门禁通过；172.504秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.0037495759850842106，PPL比=1.0037566144394419，非有限数=0。汇总R1-rope22-summary.json SHA `5943eec5db9289bfaf2315112da58de9d087b6d2fc74d2b80f1e2a7cc1b50c75`；原件索引SHA `aaaa7bfc04269d374dfbc6d8ce21946059fd9a1d7f0dcfcfb3ace1598baaed63`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D051 · 新收尾项审查与续跑

39.output_proxy：三循环独立审查及便携证据门禁通过；497.598秒，实际目标304。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}},{"rank":1,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]}]`。

离线ΔNLL=None，PPL比=None，非有限数=15892480。汇总R1-op39-summary.json SHA `d443109c933203340dafcd9ca9e7f88fffde6664b4832fba1977848d31ea8760`；原件索引SHA `f8927c03a7cb058c81c02d066beed6ffc33dc3f6c249776d4d8395a16d7e5229`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D052 · 检查点24及阶段效果汇总

检查点24原件728092字节，SHA `956128b3fb7427c2027030cda0a9800fb48e671b89c4a6df4f479e2b2621ac0e`；使用每项已归档的完整原件执行verify_checkpoint，24项均通过。审查SHA `04ec65e10f5c358decc0acb969f2ec10de039b9a3f3fcb1861b5f908f1fa76f2`；集合索引SHA `dad63c2e9bc74dd1365b94966fe612eccd1c9d822f938a1d46ad4e2171829c34`。前24个成功项已受检查点保护，row24和alias失败不混入。

阶段效果与目标汇总R1-twentyfour-effects-census.json SHA `2a970d7360dac1cd5e157e83fe897c6883bcab8e5b9bf4dc82c10b6d48d3e9b8`，24项、2278条机制—实际目标记录，剩余25项；非有限项指标为null并有原因，全部正式资格仍待RF/L3。R1继续同一Worker组，不启动第二窗口。

## D053 · 明确非致命恢复的实际覆盖与C兜底

核对当前model_failure、Norm18和Native20调用路径；文档区分辅助函数存在、产品接线、A2证明。row2/row14合并窗口强制A/B/C仍待；18/Native20及未证明合法返回的路径按任务说明§4保留原异常、宿主C隔离，不再把它们写成待补非致命接线阻塞RF，也不声称A/B通过。说明SHA `8fc20df7e2a8fbf5c2dbe512fbcfb067cf8ada5383c213b12bbd5860b6fce31d`。产品和正在运行的R1均未改动，后续实际结果再补原件。

## D054 · 新收尾项审查与续跑

26.fia_destination：三循环独立审查及便携证据门禁通过；167.863秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=0.19319789412049715，PPL比=1.213122839643884，非有限数=0。汇总R1-fia26-summary.json SHA `de0e4e637de8dfba8621f7c4ad2297f37d667c13c3d879b40d0ade024eb6ce6a`；原件索引SHA `64243c78d9834f665d42158d7562e702d9b810deef9b73a255af854d81387b3c`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D055 · 新收尾项审查与续跑

28.fia.query_partition_proxy：三循环独立审查及便携证据门禁通过；176.616秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":256,"attempted":256,"changed":256,"consumed":256,"eligible":256,"failed":0,"observed":1024,"restored":256}},{"rank":1,"counts":{"applied":256,"attempted":256,"changed":208,"consumed":256,"eligible":256,"failed":0,"observed":1024,"restored":256}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":128,"attempted":128,"changed":128,"consumed":128,"eligible":128,"failed":0,"observed":512,"restored":128}},{"rank":1,"counts":{"applied":128,"attempted":128,"changed":104,"consumed":128,"eligible":128,"failed":0,"observed":512,"restored":128}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":128,"attempted":128,"changed":128,"consumed":128,"eligible":128,"failed":0,"observed":512,"restored":128}},{"rank":1,"counts":{"applied":128,"attempted":128,"changed":104,"consumed":128,"eligible":128,"failed":0,"observed":512,"restored":128}}]}]`。

离线ΔNLL=0.08343829313572101，PPL比=1.0870181367426623，非有限数=0。汇总R1-query28-summary.json SHA `2f50468f44fc068eb92652772e3a84b70a7fcb41f1767f317db843982cd6466d`；原件索引SHA `17be8c4a1bb8422337889d67c015578f77820ae44b33f9e9f3c8ee88c90185a8`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

28适用性补充：当前命名代理只覆盖fresh prefill；源码fia28_query_partition.py明确把decode/cached prefix记为DECODE_OR_CACHED_PREFIX_OUTSIDE_PREFILL_VARIANT。本轮两rank首循环observed=1024、eligible/applied/consumed/restored=256，后两循环512/128。保留观察调用与合格调用的区别，不把decode写成已注入，不扩大历史效果代理的资格说明。

## D056 · 新收尾项审查与续跑

18.variance_over4：三循环独立审查及便携证据门禁通过；400.591秒，实际目标161。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":10304,"attempted":10304,"changed":10304,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}},{"rank":1,"counts":{"applied":10304,"attempted":10304,"changed":10304,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]}]`。

离线ΔNLL=7.9271416679395，PPL比=2771.49362300656，非有限数=0。汇总R1-over18-summary.json SHA `d63ce0654ea3e2a3db16e49126c0fb14f8502c0f3ff304d081b0be0bc57758ac`；原件索引SHA `233aee60a44b655b5068fecaecac8102db80f838b62b919064882adaf4f81cb8`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D057 · 2026-12-02T19:17:51.458789+00:00 · P5接入与恢复说明草稿

新增v1-install-and-recovery.md，SHA `47038526af0929e8577c2258a729ac59a2c20553ad6bbab23c4912d553f7952f`。限定A2组合、实际导入身份、可信bootstrap/socket、正式与验收cfe、Python兼容入口与黄区ELF的区别、C后拒绝流量及服务重建。所有实测和RF身份仍待补，不提前填通过数量；不改变产品和R1窗口。

## D058 · 2026-12-02T19:24:32.941381+00:00 · 新收尾项审查与续跑

18.variance_under4：三循环独立审查及便携证据门禁通过；402.278秒，实际目标161。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":10304,"attempted":10304,"changed":10304,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}},{"rank":1,"counts":{"applied":10304,"attempted":10304,"changed":10304,"consumed":10304,"eligible":10304,"failed":0,"observed":10304,"restored":10304}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}},{"rank":1,"counts":{"applied":5152,"attempted":5152,"changed":5152,"consumed":5152,"eligible":5152,"failed":0,"observed":5152,"restored":5152}}]}]`。

离线ΔNLL=9.686289934509077，PPL比=16095.418326978725，非有限数=0。汇总R1-under18-summary.json SHA `1f303211cc06836525b8c217168406527481122ca72df825dc081898b9d55f6a`；原件索引SHA `5f6f76afe5456c6b56d050980f258627bb078d0919363ff0a57dbd2dfd918450`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D059 · 2026-12-02T19:25:45.195190+00:00 · 新收尾项审查与续跑

31.scale_transfer_break：三循环独立审查及便携证据门禁通过；329.588秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":64,"attempted":64,"changed":64,"consumed":64,"eligible":64,"failed":0,"observed":19456,"restored":64}},{"rank":1,"counts":{"applied":64,"attempted":64,"changed":64,"consumed":64,"eligible":64,"failed":0,"observed":19456,"restored":64}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}}]}]`。

离线ΔNLL=0.4131579272610542，PPL比=1.5115837273626826，非有限数=0。汇总R1-scale31-summary.json SHA `de28d3cdbf35e201bb8ec7cd2ce4d28d593e8770c300217e4b87193279135f2a`；原件索引SHA `a5253b837e2ab67284ff773744cb9a0eb91a25cd93638732de158d6a0ae9a16c`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D060 · 2026-12-02T19:29:47.881152+00:00 · 最终登记工具及CPU门禁

新增离线final_registration.py，先核验完整RF证据链，再用现有L3门禁生成登记与正式CFE；拒绝仅验收记录、错误RF身份、重复项和损坏原件，保留原件字节。固定镜像完整CPU679项：677通过、2个既有研究入口跳过；原件`experiments/q38_a2_full_20261201/cpu-1796239763972778500.json` SHA `7534c330d2fc44c40008dc6205dd57016ed35361b8313ed62cd16faa067620cb`。680个产品文件与R5一致，不改变正在运行的R1。工具尚未用于真实正式登记，仍待RF实测。

现场恢复核查：唯一窗口p1-1796218137484134859、容器beae2e911fd7仍在运行，无summary/exit或isolation end；已读取现行任务、计划、最新发布及Git记录，继续现有窗口，不另开并发NPU任务。

## D061 · 2026-12-02T19:31:19.972275+00:00 · 新收尾项审查与续跑

31.dequant_requant_path：三循环独立审查及便携证据门禁通过；324.403秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":64,"attempted":64,"changed":64,"consumed":64,"eligible":64,"failed":0,"observed":19456,"restored":64}},{"rank":1,"counts":{"applied":64,"attempted":64,"changed":64,"consumed":64,"eligible":64,"failed":0,"observed":19456,"restored":64}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}},{"rank":1,"counts":{"applied":32,"attempted":32,"changed":32,"consumed":32,"eligible":32,"failed":0,"observed":9728,"restored":32}}]}]`。

离线ΔNLL=0.01686785034163462，PPL比=1.0170109157994713，非有限数=0。汇总R1-requant31-summary.json SHA `4d925d56428c0db0ebe311c61b21a4578b0a1b9931bccfa8b7ee8f7a7d91e85f`；原件索引SHA `c97b815a444e27e001794e78d390ce068a4c4c719d22e5a6b365151982ab02f7`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D062 · 2026-12-02T19:34:44.331559+00:00 · 检查点30及阶段效果表

第30项检查点原件729035字节，SHA `6551212f55d621941982aaaea359d5725c37fcbc3588d4cd876d8a886066e95a`。逐项重新核验原件SHA和verify_checkpoint，30项全部通过；审查SHA `a5154eaf1f3e6c401ecb0f5e2508c2ca94f47da565a8c5883324c01e1f20115a`，集合索引SHA `617b15aa795672a0b06c7ad8c24301781222219a292be0fb6a261b42be66351e`。成功段受保护，row24和alias仍为待修复项，不混入通过集合。

阶段效果表与实际目标汇总SHA `85926794dbed93416f032d4929863326a8ca7d7f1b19a9558d27dabc4ec2fa50`，30项、2634条机制—目标记录；其余19项仍待后续流程，不授予RF/L3正式资格。运行探针仍在审查共享回执，Worker未退出；继续后四项，不并发新窗口。

## D063 · 2026-12-02T19:48:48.783928+00:00 · R6工具齐备开发候选

R6源码1dcadf47，产品680文件及Native与R5完全一致，实现SHA保持 `2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。完整CPU679项（677通过、2既有跳过），无设备安装555清单/477源码/14持久provider通过；安装原件SHA `1ea89c10013e378d439f9404ede25468a0956bb895f6ceb146aeaf33731015ff`。比较SHA `ccb9ddb1108db1dec87dcf4a60ccbbed0d5991e616a0a7407cd470cb564e2741`。补齐当前源码工具包后，下一修复窗口改用R6；当前R1不热改。未做强制失败证明，不是RF。

## D064 · 2026-12-02T19:56:52.183101+00:00 · R1到R6的直接产品差异证明

用两个发布的完整manifest重算：19个新增或修改文件、661个不变，三份Native不变；与已审查R1→R5差异完全相同。R1-R6-impact-review.json SHA `c13593e6cd7c08d47a0713b3d735605224de8630feec61eaa20edf0a4dac3c53`，逐项保留49项正常语义审查及失败路径影响，附R5→R6全字节相同证明。该文件不是实机等价结果，旧发布通过项仍须RF逐项新进程精确复核。当前窗口和测试参数不变。

## D065 · 2026-12-02T20:43:13.218656+00:00 · 新收尾项审查与续跑

external.row37_rounding_trunc：三循环独立审查及便携证据门禁通过；3567.273秒，实际目标304。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}},{"rank":1,"counts":{"applied":19456,"attempted":19456,"changed":19456,"consumed":19456,"eligible":19456,"failed":0,"observed":19456,"restored":19456}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}},{"rank":1,"counts":{"applied":9728,"attempted":9728,"changed":9728,"consumed":9728,"eligible":9728,"failed":0,"observed":9728,"restored":9728}}]}]`。

离线ΔNLL=0.7916007292641273，PPL比=2.2069262918217483，非有限数=0。汇总R1-round37-summary.json SHA `907385eb17c8dec7a138e16a98445b5b77e0fcdc4f08ef4e8d029f1ea93145db`；原件索引SHA `749288092b0c3247c623e30a9b9e1b1740771f6b559cf1f81029e1746ccc8317`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D066 · 2026-12-02T20:51:52.453340+00:00 · 新收尾项审查与续跑

39.matmul_range：三循环独立审查及便携证据门禁通过；505.373秒，实际目标176。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":11264,"attempted":11264,"changed":11232,"consumed":11264,"eligible":11264,"failed":0,"observed":19456,"restored":11264}},{"rank":1,"counts":{"applied":11264,"attempted":11264,"changed":11234,"consumed":11264,"eligible":11264,"failed":0,"observed":19456,"restored":11264}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":5632,"attempted":5632,"changed":5616,"consumed":5632,"eligible":5632,"failed":0,"observed":9728,"restored":5632}},{"rank":1,"counts":{"applied":5632,"attempted":5632,"changed":5617,"consumed":5632,"eligible":5632,"failed":0,"observed":9728,"restored":5632}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":5632,"attempted":5632,"changed":5616,"consumed":5632,"eligible":5632,"failed":0,"observed":9728,"restored":5632}},{"rank":1,"counts":{"applied":5632,"attempted":5632,"changed":5617,"consumed":5632,"eligible":5632,"failed":0,"observed":9728,"restored":5632}}]}]`。

离线ΔNLL=-0.007006104975107038，PPL比=0.9930183805622357，非有限数=0。汇总R1-range39-summary.json SHA `38b9585403e6166464b838c29722a2e90622aae5e82560e9f30e47a5a9d985a6`；原件索引SHA `7118691c9e88497d86314d503f58f49867021e29509cc17833b8dd38cf3b2f39`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

## D067 · 2026-12-02T20:57:09.362711+00:00 · 新收尾项审查与续跑

external.row40_cross_block：三循环独立审查及便携证据门禁通过；338.944秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}},{"rank":1,"counts":{"applied":1024,"attempted":1024,"changed":1024,"consumed":1024,"eligible":1024,"failed":0,"observed":1024,"restored":1024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}},{"rank":1,"counts":{"applied":512,"attempted":512,"changed":512,"consumed":512,"eligible":512,"failed":0,"observed":512,"restored":512}}]}]`。

离线ΔNLL=None，PPL比=None，非有限数=11919360。汇总R1-cross40-summary.json SHA `9135af11b0efcf4eef3c5f6843ae45b3a4c510920f123b925c1da875154f19ae`；原件索引SHA `80d31ac7f6c9b7773e08823544014de75f2a8db2d42cb041a9d7b31bb2eb8bc1`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

补充范围与效果说明：39mr只覆盖W8A8本地列分片的选定单元，不给非量化或归约后输出授予资格；范围记录SHA `c9e030dc6d0b52b3fb83055c6ac65038fbd600df103ea0544c47b9f2ad77a6c6`。row40 cross-block从位置1出现非有限logits；NLL/PPL/KL不可用，保留null及原因。JS、top1和relative L2来自仍有限的首位置子集（16个rank-local位置），不能解读为整个故障轨迹正常；极小负JS为数值舍入，原件不改。三循环及OFF/health仍按完整指纹审查。

## D068 · 2026-12-02T20:58:56.548632+00:00 · 新收尾项审查与续跑

41.tail_column：三循环独立审查及便携证据门禁通过；163.295秒，实际目标16。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":768,"attempted":768,"changed":768,"consumed":768,"eligible":768,"failed":0,"observed":1024,"restored":768}},{"rank":1,"counts":{"applied":768,"attempted":768,"changed":768,"consumed":768,"eligible":768,"failed":0,"observed":1024,"restored":768}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":384,"attempted":384,"changed":384,"consumed":384,"eligible":384,"failed":0,"observed":512,"restored":384}},{"rank":1,"counts":{"applied":384,"attempted":384,"changed":384,"consumed":384,"eligible":384,"failed":0,"observed":512,"restored":384}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":384,"attempted":384,"changed":384,"consumed":384,"eligible":384,"failed":0,"observed":512,"restored":384}},{"rank":1,"counts":{"applied":384,"attempted":384,"changed":384,"consumed":384,"eligible":384,"failed":0,"observed":512,"restored":384}}]}]`。

离线ΔNLL=0.0973772843629524，PPL比=1.102276166741324，非有限数=0。汇总R1-cache41-summary.json SHA `15c73dbba7ccc50ffb9e8e8ec75617dd580908ea66dce6f6599463cabace0143`；原件索引SHA `baf82ed7a6a96d9ee7abc738f080accd0bc13d857ea929867a286d66ac8531f3`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R1窗口，不重跑已收尾项。

41适用性：native_kv41.py只把已证明同请求writer/consumer的paged decode列为eligible；prefill明确记录PREFILL_DIRECT_KV_NOT_PAGED_DECODE。首循环两rank各observed=1024、eligible=768，后两循环512/384，不把被观测的prefill冒充已注入。34项现已审查，R1尚待全服务收尾和隔离撤销，row24与alias留在修复窗口。

## D069 · 2026-12-02T21:05:18.446470+00:00 · R1收尾与R6修复窗口

恢复现场核对：R1控制器正常退出，完整服务收尾34项通过，2项FAILED_SAFE_TO_CONTINUE；原件和隔离end已归档，审查SHA `a4aed645f6da9e6b735d682ce5bf7df76b59f530c2dc6ff0f58c2f2e12024d13`。已推送的34项不重跑三循环；汇总实际目标行数3146，不是模型层数或正式资格数。

新环境与原环境硬件、镜像、软件、模型SHA、TP/eager完全一致，比较见R6-repair-environment-comparison.json。启动R6修复窗口 `/home/dcat-q38-full-20261201/p1-1796245504394451524`，PID 4097282，源码清单SHA `284095814b60a883716ac24f84c42a0477d8c7526fd1b591e4fa109ccbcbaf52`，实现SHA `2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。仅跑row24与alias；此前合并row2 B、row14 A/B强制恢复，后续row24三循环证明服务可继续；结尾做C防护。卡2/5有界隔离，窗口结束撤销。

row24使用已CPU验证的采集修正；alias仅作原机制一次确认，如仍因未写原始base字节波动导致指纹不一致，则v1关闭，不人为清零。R6尚未获得强制失败实测，不能写成RF或L3资格。

## D070 · 2026-12-02T21:10:45.712042+00:00 · RF复核集合预检

34项验收便携原件重新走现有门禁，通过；以R6实现预演最终计划，34项都来自R1，因此各自需要新进程单循环，不能借同类别代表替代。分组12仅用于实际部署分类，不减少这34次复核。试点为external.row14_fp8_head_post及18.api_half。计划SHA `e911e13d611a2ac903b106019849806355ad308c444e6800362c89f12992db91`，尚未确定RF、不给正式资格。

首次组装输入把row10内容寻址原件目录误当bundle根，门禁FileNotFoundError拒绝；原件不动，仅更正计划输入的目录，r2输入通过。失败草稿移至evidence留痕，产品/测试源码均未变化。当前R6模型已启动，持续等待强制失败和修复项实测。

## D071 · 2026-12-02T21:16:12.591904+00:00 · row24修复闭合与持久恢复实测

row24三循环独立审查通过，133.828秒，每rank每循环eligible/applied/changed/consumed/restored各32、failed=0，原件完整计入32次真实采样消费。每rank29次sampling score变化、3次未新增score变化；模型logits和最终4-token文本未变化。沿用第24行已声明的采样专用语义TOKEN_DISTRIBUTION_NO_LOGITS_CHANGE_REQUIREMENT，不把sampling score称为模型概率/回答退化；不做teacher forcing，NLL/PPL为null并附原因。摘要SHA `abadcb805196b8386f96b910a5a820f44d67499ae69965a72753e925b62fcad2`；尚无RF/L3资格。

row2写后B、row14写前A及写后B原件独立审查通过，SHA `61504eb9745fc58a1852857bb2685b3d9e8e9f36123dbb3703ce0d4989bfeec2`。B仅在rank1制造证明不足，两个rank均完成真实标准恢复：排空、字节、资源、金丝雀；无挂死。A两rank写入账本为空。恢复后紧接的row24三循环A/B/B、原Worker身份和原件SHA全部吻合。故障项本身仍记FAILED，不掩盖失败；C防护与窗口收尾待后续。row2 A、18/Native20 A/B未获实机证明，仍明确保留C兜底，不借用本结果。

alias正在进行唯一原机制确认；不重放或初始化原base缓冲。

## D072 · 2026-12-02T21:21:52.557402+00:00 · 文本收口与B8安装版窗口

R6修复窗口正常退出、隔离end已核对；row24完整收尾通过。alias原机制确认重复同因：两rank在第17次真实写入（索引16、首decode、layer3）原base旧字节不同，期望写入内容相同，restored=before。机制文件与R1逐字节相同。按D044和任务兜底，alias记V1_CLOSED，关闭该确定性组合资格，不注零、不缩范围、不放宽指纹。关闭审查SHA `da1e3089081cdc28d54db6666811e4cf79cfaf39a9f729f298fc8aad2e83479a`；原件完整保留。文本36项现为35项三循环审查通过待RF/L3、1项v1关闭。

C原件独立核对通过：单rank故障全组C，真实第一请求200，扣留真实金丝雀的证明后readiness503、后续推理503、新enable4、后端提交数1；该服务随后结束，隔离撤销。证据SHA `9ba0a0d71d4c8cc2ddc58c90ae90c9f98a113969e5be218dc02b17ecd9eb63c3`。

新窗口环境复核一致，B8使用R6三个实际安装wheel，root `/home/dcat-q38-full-20261201/p1-1796246390599634456`，PID 4192290，source manifest `094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`。合并dcat用户路径、B8负例和正式收尾后的普通宿主C测试。R6产品CPU/安装/持久A2门禁已齐，普通C待本窗口；不提前称最终RF。

## D073 · 2026-12-02T21:29:31.143263+00:00 · 文本profile部分产物

已按逐项审查原件生成text-profile-effects-census-r1-r6.json，SHA `b45b75c403282684493637e9608b8b459055af84a1d5fc0c8101dfe48941f60f`：35项三循环审查通过、1项关闭、3147条机制目标行；正式通过数仍0，RF/L3待补。text-profile-reviewed-results.md逐项列实际发布、目标数和两rank首循环changed/applied，并明确其余循环引用、39mr/41/28范围、非有限及采样效果限制。

B8已安装wheel用户路径和前置负例正在执行，最终结果仍待完整收尾；此条不提前登记B8。剩余其他profile共13项。

## D074 · 2026-12-02T21:35:49.814887+00:00 · B8完成、RF候选与8K启动

B8三循环原件独立审查通过，实际目标304；两rank首循环applied1824，changed1820/1816，后两循环applied912、changed910/908，failed全0。完整指纹、消费者、字节/资源/OFF/health、单请求负例和非串行金丝雀拒绝均通过。ΔNLL0.1583468，PPL比1.1715724，首分歧位置1；prefill prompt NLL不变不抵消decode效果。摘要SHA `e50a06faf1c2acfa2f1314f438425c6b09e011d24cc8bb7e1f0f255593530ca2`。

安装wheel检查477文件；真实Host37模块、rank0/1各95模块逐文件SHA与wheel核对一致。dcat9条命令及重复inject/clean负例通过、两rank审计零；明确Python兼容入口、PRODUCT_ACCEPTANCE_ONLY，不冒充黄区ELF或免许可资格。普通C扣留真实返回的完成证明后first/next/ready503、enable4、后端只提交1次、首次失败保留；窗口正常结束并撤销隔离。控制审查SHA `3e76c253f100217559fd23bd0d64b5c8132a1ebd6d74b1f611fbb02e0125d071`。

R6现满足完整CPU/安装/Native/选定强制失败A2条件，登记为RF候选（尚非最终资格），readiness SHA `f917bd34e3288ae01a44cabbe001f5ea16af2f73acde528912ab9fc3f9a663fc`。后续若共享代码再修才换候选；未证明的18/Native20等模型边界继续显式C兜底。

8K安装版窗口启动 `/home/dcat-q38-full-20261201/p1-1796247329134135359`，PID 97451，源码清单 `094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`。按固定8192部署、真实4096阈值、短请求负例、三循环；API prompt scoring关闭以避免既知采集OOM，保留同前缀真实decode采集。不重跑已通过项。

## D075 · 2026-12-02T21:42:24.038972+00:00 · queue恢复记录

核对任务说明、计划与HEAD 7a9e1189；远端8K窗口仍在运行，仅一本任务容器，隔离末条start、效果首循环已出现，没有收尾或失败记录。继续监控原窗口，不启动第二任务、不重置已通过项。下一视觉环境身份已只读获取，与8K硬件/镜像/软件/模型/TP/eager一致。恢复记录SHA `5ee54450b16120ddd65958cd9d3f5d3606cac1970ecdb13777c1ddcaf4a1bd44`。本记录不授予资格。

## D076 · 2026-12-02T21:48:40.605655+00:00 · 8K闭合、视觉启动

8K三循环原件和便携门禁通过，目标16；每rank首循环eligible/applied/changed/consumed/restored各1024、后两循环各512，failed全0。8192部署、4608真实请求越过4096阈值；512短请求无写入且输出精确相同，两个rank拒绝错误阈值/类型。完整恢复/服务收尾通过，477安装文件核对通过、窗口597.419秒并撤销隔离。摘要SHA `04322f766d9d9054a8d8ea9068e9f5f1c1419f640179afbd62ac075b4cf695d5`，控制审查SHA `f86f4b63f216532af7f6acf3409a8180fcc3fe7fde22c8b4807766c208f85d57`。ΔNLL0.102889、PPL比1.10837、文本变化、无非有限；API prompt scoring按8K既定口径不适用，不冒充已有。正式资格仍待RF/L3。

视觉9项安装R6窗口 `/home/dcat-q38-full-20261201/p1-1796248003976986038`，PID 169294，源码清单 `094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`，环境与8K相同。随后通信两项，原生HCCL优先。源码语义审查索引与R6同版本字节证据已准备，仅供后续实际RF链引用，不代替运行指纹。

## D077 · 2026-12-02T21:52:34.511271+00:00 · B8/8K部分产物与37项RF计划

B8-8K-effects-profile-summary-r6.json 与 b8-8k-profile-reviewed-results.md 已按原件生成，保留实际部署、逐rank计数、同前缀decode指标、API评分不适用原因及截断回答限制，不增加资格。37项验收bundle重新经原门禁检查，RF预案为37次实际运行、15个精确部署/类别分组；34项旧发布逐项各一循环，R6上的row24/B8/8K各有自己的代表请求，不能跨profile借用。试点row14_fp8_head_post与18.api_half，当前尚未执行。计划SHA `a7d594b2d4637d3740193572cb4858e9254e5eb608d38ae08698ab07e36d9ede`。视觉窗口已出现STARTED报告，继续监控。

## D078 · 2026-12-02T21:56:33.881101+00:00 · 新收尾项审查与续跑

external.conv3d_compute_downcast：三循环独立审查及便携证据门禁通过；145.443秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.005535482477598684，PPL比=1.0055508315692019，非有限数=0。汇总R6-vis-downcast-summary.json SHA `b55d8db661f3c74fec996a70de382ad4c8397edf0b6c9295216c72ad7c056021`；原件索引SHA `e5729f48ab0616c69cc8ec3aca3df9ee9886575846f42411a8e86f0704134a92`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D079 · 2026-12-02T21:59:23.828843+00:00 · 新收尾项审查与续跑

17.spatial_padding：三循环独立审查及便携证据门禁通过；144.277秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.2875618865950416，PPL比=1.333173095153722，非有限数=0。汇总R6-vis17-summary.json SHA `8188c9af7a1c7bf88a12bdb17547bc32acc8a53d07e35c84ba787d5660b51a20`；原件索引SHA `4e386c98648be6766f72b5a61b43329f7102cb1851824ec45d95ea17fba8b38c`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D080 · 2026-12-02T22:01:15.560591+00:00 · 新收尾项审查与续跑

external.conv3d_output_gain：三循环独立审查及便携证据门禁通过；145.583秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.08122709911563787，PPL比=1.0846171842031878，非有限数=0。汇总R6-vis-gain-summary.json SHA `522934896aeb79d22653ae4a63837116880ef9bef155c91cbf9974d4db2ebbff`；原件索引SHA `126fccbfd68b0dfd8b6e2a433dea9825df4b128065ec3be33aa373758ef420e1`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D081 · 2026-12-02T22:03:52.925124+00:00 · 新收尾项审查与续跑

20.operator_input_precision_transform：三循环独立审查及便携证据门禁通过；145.236秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.10593528649824405，PPL比=1.1117499289475876，非有限数=0。汇总R6-vis-input-summary.json SHA `f6a84a2eac879fa23ab732f3924bc1a9f18415dacc9d27fc1b88ddc8630ba00d`；原件索引SHA `91295d1d729097019d1d5a4df2df4101dc0840cc7a908e481c74dc1fa6fa7638`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D082 · 2026-12-02T22:06:10.781471+00:00 · 新收尾项审查与续跑

32.conv3d_input_e4m3range_fakequant：三循环独立审查及便携证据门禁通过；145.815秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.029617450090777136，PPL比=1.030060409056123，非有限数=0。汇总R6-vis32-summary.json SHA `9d1cf2cdf43c66b1e6e3007510df2c945abab978083258cc5a57d3db1618ac16`；原件索引SHA `af84a255c69d9bd4bc87121feca4e4812de87ed4d0ce6b19f975d75c9c320b70`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D083 · 2026-12-02T22:08:35.348951+00:00 · 新收尾项审查与续跑

external.conv3d_internal_recompute：三循环独立审查及便携证据门禁通过；146.095秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.005535482477598684，PPL比=1.0055508315692019，非有限数=0。汇总R6-vis-recompute-summary.json SHA `5e7800b1e41404c23644de9a4e0dc96c0bb768d0c40d2a3531a0b336ec4477e9`；原件索引SHA `7f68fba78eda30e5ed9a6048013bf101f8568f3b2dc3a705ee13b95a3b1124af`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D084 · 2026-12-02T22:09:16.499536+00:00 · 视觉六项检查点

六个已收尾视觉项均以其原始完整hidden/logits和服务基线核对检查点，通过；检查点审查SHA `0c615ca78021954ea57640426ee7ab1b75f03a835e1523699241b9a3a41bf6cb`。首段六项证据保留，后续失败不抹除该段。逐项仍待RF/L3，不登记正式通过。

P5制品准备只归档同一R6身份：680源文件逐字节核对（其中599在候选source.zip、81为该源码提交的非安装文件），完整身份源码ZIP约2MB；三Native及sidecar、两类构建回执与来源SHA已核对。P5-R6-artifacts-preparation.json明确PREPARATION_ONLY_NOT_P5，不新增资格或更换候选。

## D085 · 2026-12-02T22:11:52.408883+00:00 · 新收尾项审查与续跑

20.operator_input_precision_transform.bits4：三循环独立审查及便携证据门禁通过；145.571秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.12156159144553237，PPL比=1.1292589164723221，非有限数=0。汇总R6-vis-bits4-summary.json SHA `2f99005d027ba632b43a308ee9a542577a532dd057f02cc9953ca51f801b5626`；原件索引SHA `377cf7d85f961f0b38294bcef9fcb5d977a3f37f63cce2d33a15006df53a837e`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D086 · 2026-12-02T22:14:01.722858+00:00 · 新收尾项审查与续跑

20.operator_input_precision_transform.bits2：三循环独立审查及便携证据门禁通过；145.458秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.04631451389438058，PPL比=1.0474037822008346，非有限数=0。汇总R6-vis-bits2-summary.json SHA `940ea2c39b973bc622a10820b17df80828588e96056af377a236599aee78d156`；原件索引SHA `483857d3deaa743e4b4cf0af7dba72d709433abf7f5f059ce4e38731392078a0`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D087 · 2026-12-02T22:16:16.236921+00:00 · 新收尾项审查与续跑

20.operator_input_precision_transform.to_fp16：三循环独立审查及便携证据门禁通过；145.852秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}},{"rank":1,"counts":{"applied":16,"attempted":16,"changed":16,"consumed":16,"eligible":16,"failed":0,"observed":16,"restored":16}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}},{"rank":1,"counts":{"applied":8,"attempted":8,"changed":8,"consumed":8,"eligible":8,"failed":0,"observed":8,"restored":8}}]}]`。

离线ΔNLL=0.005535482477598684，PPL比=1.0055508315692019，非有限数=0。汇总R6-vis-fp16-summary.json SHA `0e9a73115e4f909becbd3e828d9f35126ff1d73dc950471c3eb66f0cf3459e91`；原件索引SHA `e296572adfad2a44abc60bb7266dd0aeda8b4538b284a66a73f1aa992e7d18b8`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6视觉窗口，不重跑已收尾项。

## D088 · 2026-12-02T22:17:46.394929+00:00 · 视觉profile完成与通信接续

视觉9项全部三循环和全服务收尾独立通过；窗口1763.725秒、exit0、477安装源码核对通过、隔离end；审查SHA `cce53c2fcc1a727f72dc8569fbfd32a140bd748a40a6b32c0cb3a7e4c34a1836`。逐项效果和census已生成，32与2-bit文本未变而logits变化，其余有文本差异；全部4token截断，不作准确率评级。

通信窗口 `/home/dcat-q38-full-20261201/p1-1796249800965568550`，PID 354762，源码清单 `094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`；前窗口九项全部成功、无遗留本任务容器且隔离撤销后才启动。环境复核一致，原生HCCL先于入口变体，每项16token、两owner三循环。现46项审查通过、1项V1_CLOSED、2项待验；正式资格0，等待RF/L3。alias关闭项也已从原件提取实际16站点及三个循环效果，不导出正式可执行能力。

## D089 · 2026-12-02T22:25:12.956561+00:00 · 恢复现场与RF试点准备

远端控制器354762仍存活，仅本任务通信容器e4a25af5b51c运行；当前root `/home/dcat-q38-full-20261201/p1-1796249800965568550` 无summary，隔离仅start尚无end，原生HCCL项STARTED。继续原窗口，不另开NPU作业。HEAD 9e53afac；无产品代码改动。

46份验收侧证据重新通过final_run_plan门禁，需41次新进程运行、19个类别/实际部署分组；计划SHA `8940b5e6601ae8f237c5f3a82cf2945b2bf5e9d502fe989ea1340cebb5956095`。通信结束后纳入两项并生成最终计划。RF试点按规则选持久row14_fp8_head_post、临时18.api_half，并加入external.module_input_gain作为第三项，一次完成持久/公共/外部的安装后dcat路径；B8路径已有R6原件。试点精确指纹门禁通过才展开其余，不授予提前资格。

## D090 · 2026-12-02T22:40:34.851047+00:00 · 新收尾项审查与续跑

external.row38_hccl_int8：三循环独立审查及便携证据门禁通过；965.33秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":33024,"attempted":33024,"changed":33011,"consumed":33024,"eligible":33024,"failed":0,"observed":33024,"restored":33024}},{"rank":1,"counts":{"applied":33024,"attempted":33024,"changed":32781,"consumed":33024,"eligible":33024,"failed":0,"observed":33024,"restored":33024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":16512,"attempted":16512,"changed":16504,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}},{"rank":1,"counts":{"applied":16512,"attempted":16512,"changed":16392,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":16512,"attempted":16512,"changed":16504,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}},{"rank":1,"counts":{"applied":16512,"attempted":16512,"changed":16392,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}}]}]`。

离线ΔNLL=0.21078621238603262，PPL比=1.2346483743144594，非有限数=0。汇总R6-comm-native-summary.json SHA `dc89257c988802abe65893d985a42232ad41bf08b4464f26b02b236867c625c7`；原件索引SHA `1425d3a0938381a646a3ad4581afb89ef4ab43a88ecbc72dec87269f74514ef6`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6通信窗口，不重跑已收尾项。

## D091 · 2026-12-02T22:55:48.263826+00:00 · 新收尾项审查与续跑

external.row38_entry_int8：三循环独立审查及便携证据门禁通过；908.162秒，实际目标1。

逐rank计数：`[{"cycle":0,"ranks":[{"rank":0,"counts":{"applied":33024,"attempted":33024,"changed":33013,"consumed":33024,"eligible":33024,"failed":0,"observed":33024,"restored":33024}},{"rank":1,"counts":{"applied":33024,"attempted":33024,"changed":32779,"consumed":33024,"eligible":33024,"failed":0,"observed":33024,"restored":33024}}]},{"cycle":1,"ranks":[{"rank":0,"counts":{"applied":16512,"attempted":16512,"changed":16506,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}},{"rank":1,"counts":{"applied":16512,"attempted":16512,"changed":16390,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}}]},{"cycle":2,"ranks":[{"rank":0,"counts":{"applied":16512,"attempted":16512,"changed":16506,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}},{"rank":1,"counts":{"applied":16512,"attempted":16512,"changed":16390,"consumed":16512,"eligible":16512,"failed":0,"observed":16512,"restored":16512}}]}]`。

离线ΔNLL=0.2066585668675539，PPL比=1.22956268666384，非有限数=0。汇总R6-comm-entry-summary.json SHA `54e1807c5a38d40b844ec337e93491ae8bd5a940f17f50fa88aefb8f2dd50738`；原件索引SHA `663c1a0828ea2bb7f08100a7f0aea0d960a28b11b9ff58c4d3a3ec9fb128f56a`。

消费者、字节恢复、资源清零、OFF/health及两owner同Worker重开由原件审查；仍待RF和L3，不授予正式资格、不分E1–E4。继续原R6通信窗口，不重跑已收尾项。

## D092 · 2026-12-02T22:58:49.081754+00:00 · 通信收尾、RF试点启动

通信2项三循环与服务收尾通过，477安装源码核对、exit0、隔离end；审查SHA `dfa5a1c5193dd8eab4e80beee9721fa7a7922c1c28d48af06ccefa1e4c427940`。49项中48项验收侧通过，alias1项关闭；正式资格仍待RF/L3。最终计划42次运行、20个类别/部署分组，SHA `1863210da121261043b0750db218f387b9601cb8215aafbaa594d17f2827f09b`。

环境身份不变且旧容器退出后，启动RF三项试点：row14_fp8_head_post、18.api_half、module_input_gain，并合并dcat路径。窗口 `/home/dcat-q38-full-20261201/p1-1796252362518764155`，PID 620988，源码清单 `094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`。试点未通过前不展开其余复核。

## D093 · 2026-12-02T22:59:43.933599+00:00 · 通信profile产物

两项效果/census表已生成：R6-communication-effects-census.json SHA `b0753b550074325ccbf740b98c4bb0f7880fd1d713f42401d155cef27e3c5659`，实际通信站点各1处、两个owner三循环八项计数、ΔNLL/PPL/完整离线指标及原件索引保留。16token截断不作准确率评级，API prompt故障匹配位置缺失保留null，不冒充强制decode指标。RF试点仍运行，未改变已验收产品字节和许可门禁。

## D094 · 2026-12-02T23:15:07.625615+00:00 · RF三项试点通过并展开文本32项

持久row14_fp8_head_post、18.api_half、external.module_input_gain在新Worker进程的logits/hidden/hit指纹与R1原验收精确一致，OFF/health、区域和资源恢复及收尾全部通过。独立链核验SHA `9ec0c05a996c909516d1b808b07de7e4ba26d96258ddd1e5d9078c17fb4f75af`。安装后dcat的三个代表各9条命令、真实请求、重复inject/clean退出4、all-rank audit=0，Host与两个Worker加载路径和文件SHA对上原wheel；Python兼容入口，不声称黄区ELF或免许可路径。B8同类路径已有R6证据。

试点窗口exit0/隔离end；同镜像/驱动/固件/模型/软件身份核对后启动文本32项RF单循环：`/home/dcat-q38-full-20261201/p1-1796253260647911752`，PID 716644，源码清单`094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d`。原始3循环不重跑。余39次按文本32、B8、8K、视觉4、通信1推进；L3/P5尚未完成，不提前资格化。

## D095 · 2026-12-02T23:24:17.461266+00:00 · P5原件归档第一部分

48项验收侧内容地址对象、alias关闭原件、已审查的恢复/安装/窗口控制原件去重归档：844对象，原始8679266344字节，ZIP 945392605字节，SHA `f8685926eff01f5f231b1927f2b7ab95dfa282e10b9f0c8aed8bbb5c6497c098`。逐文件原SHA与ZIP解压字节SHA均验证，不替换原件，不授予资格。Git仅提交P5-acceptance-originals-r6-index.json；945MB原件包留在D盘evidence，供P5索引引用。RF新进程原件将独立成第二部分，不重写此归档。文本32项RF窗口仍运行，当前无已报告失败。

## D096 · 2026-12-02T23:33:41.295494+00:00 · 续跑现场核对

当前RF文本窗口控制器716644及唯一任务容器仍存活，最新原件显示前7项已完成单循环，第8项开始；尚无窗口summary或隔离end，继续监控，不另开NPU窗口。启动记录SHA `b8427957f952a65577e44da9efb426e60364f4922f1ffa2b8ffd03699faefc98`。沿用R6冻结字节及已通过3项RF试点，不改产品，不重跑已完成三循环。文本收尾后按序接B8/8K、视觉4、通信1，并继续最终链审查及P5。

## D097 · 2026-12-02T23:48:08.669655+00:00 · 离线登记试点与交付准备

对已完成RF的持久row14_fp8_head_post、公共18及外部module_input_gain实际调用final_registration.build，全链重审通过，生成试点L3和正式cfe；审查记录SHA `ab67844dc63b980999135d15d01ed0065629a09ec06ff6649a2abc3a14149cda`。仅为离线生成验证，未写入服务，也未将其余项标通过。48项最终登记仍待RF全链。安装说明更正文件路径并区分已实测验收许可dcat路径与正式部署权限，补上原件归档恢复/重审命令。产品字节未变；文本RF按原窗口继续。

## D098 · 2026-12-03T00:20:04.777370+00:00 · RF文本中段只读核对

13项已完成单循环的logits、hidden、实际命中指纹与原验收精确一致；只读预核对SHA `2cacf4fe34f718382f0c5a4f1e64783af8e0e69aa1020643b48c4fd0ff5560d9`。仍待整窗收尾、完整原件转存与最终门禁，不作为正式登记。当前同一文本窗口继续，之后接B8/8K、视觉4和通信1。为P5发行目录增加Git原字节保留规则，防止CRLF转换破坏回执SHA；不改产品。安装示例以实际验证过的验收许可模式为默认，不声称免许可或黄区ELF实测。

## D099 · 2026-12-03T00:29:20.133622+00:00 · RF中段身份与计划同步

RF文本前18项只读指纹预核对全部一致，含所有KV命名变体；记录SHA `c0b9d550044b958bfb86030c9e4ecd0edf1746f1c064bd363c5336d1f8c63056`。没有新增失败，完整链仍等待窗口收尾。p4的active_window从已结束的R6通信窗口改为实际运行的RF文本窗口716644，旧值移到last_acceptance_window；不重置任何通过项、不修改原件。

## D100 · 2026-12-03T01:01:14.263714+00:00 · RF文本收尾与B8/8K接续

文本32项单循环全部完成，整窗6298.176秒、exit0、服务缓存清零、477个安装源码核对、隔离end均通过；窗口控制审查SHA `5139e6fe13b7a3781ccaf03889c2f7bdd47aaf8f2a1f6321a319ea44742e45f0`。完整RF链逐项审查开始，不由窗口汇总提前登记。

原窗口结束后重新核对镜像/软件/模型/驱动/固件，启动 `/home/dcat-q38-full-20261201/p1-1796259613202388549`，PID1381160，B8后8K。源码清单仍094cebeecd93ceadbb7e861b7608a7f7b9b9724949c22ab4052bfac7c2d7859d；未改产品字节。失败边界文档开头明确D072/D074为当前已实测结论，历史尚待段不作为新增待办。

## D101 · 2026-12-03T01:09:05.361029+00:00 · RF文本32条完整链审查完成

32条原件链全部通过最终发布门禁，索引SHA `ca6d4e6548628a53140d49778a88b18a5768bbdea623c935497afca7fe869604`。包含真实消费者、逐rank计数、区域/资源/OFF健康恢复、完整logits/hidden/hit精确比较及新Worker身份；并非仅采用窗口摘要。连同3项试点共35次实际RF复核完成。B8/8K原窗口仍继续，随后视觉4和通信1；不重跑已完成项，不改变R6字节。48项三循环摘要路径和49项元数据入口已核对，正式L3等待其余RF证据。

## D102 · 2026-12-03T01:16:53.279585+00:00 · B8/8K最终链通过与视觉接续

B8和8K各1次新进程复核完整链通过，logits/hidden/hit精确比较、真实消费者和恢复闭合；窗口耗时分别502.247/425.834秒，每个服务477源码安装核对，退出0、隔离end。审查SHA分别`13f169ed4f385eb2248d6f615164179d759f78cd92a95f6471f33bff61e96169`、`eedcadf209bc10880fe3521ec8209f4e833e90558babf93ad436602d58421021`。累计37次实际RF链通过。视觉4代表窗口已启动：/home/dcat-q38-full-20261201/p1-1796260599809538968，PID1494876；同R6源码和环境，随后通信1。独立安装三wheel后仅从安装目录导入，3试点L3重审通过；最终48项将使用相同方式从P5解压件和原件归档再审。

## D103 · 2026-12-03T01:27:40.922298+00:00 · 33/34暂缓、8/13路线及软恢复范围说明（不改执行）

按负责人要求补充说明，详见v1-scope-and-recovery-clarification.md，SHA `3db991aaec17a755cf3be6540e361ca4d611db7baef8811d8abebedd350f935a`。33不仅有Source105小模型/旧栈单点，也有11-23 A2/0.26/Qwen3.8 TP2方向A公共HTTP两owner证据；旧表“A3未闭合”不能作为A2技术阻塞。当前暂缓源于12-01范围决定及本轮49项缺少33长prompt/三循环/RF资格链。复用方向A补纳入估计6–12小时含1–2小时A2窗口；移植Source105原生S2另估2–5工作日以上。34已有split-K转换机理代理和真实消费/恢复；旧相对误差口径失败后已批准ULP，但全量新口径验收未做，随后明确暂停。补完整ULP及产品三循环/RF约6–12小时，非必过承诺。

库行8是CP恢复索引，不是公共MoE 8；现TP2/KV heads4及0.26 PCP/非MLA守卫不满足，V4仅是后续普查方向，不能先宣称支持。库行13需MoE router/top-k/dispatch，当前dense Qwen3_5无此链，V4待独立证据。只读当前config SHA191e0af2…与本轮登记一致。

模型步骤A/B承诺限已实测位置：external.row2_faulty_requant的QMM返回后B；external.row14_int8_token_post的producer返回/写前A与真实消费者后B。其他机制/位置无逐项强制失败证明，按C兜底；附49项逐项表及C普通请求/readiness/enable隔离规则。控制面拒绝不混作模型A/B。范围、代码、R6身份、49项队列及原件均不变，视觉/通信继续。

## D104 · 2026-12-03T01:28:39.921530+00:00 · 视觉RF四链通过、通信接续

视觉四代表完整链通过，原验收与新进程logits/hidden/hit精确一致，恢复及477安装源码核对完整；整窗589.926秒、exit0、隔离end，控制审查SHA `456b9243ddd7d8057ab5c054de3bb8fb52149e5a4c9edec11b0b44a2237182ca`。累计41次实际RF链通过，最后通信窗口/home/dcat-q38-full-20261201/p1-1796261251366818764，PID1566950；同R6实现与环境，只跑既定external.row38_entry_int8代表。原生通信项的完整三循环保留，跨进程复用仍须同类别及精确部署SHA门禁。

## D105 · 2026-12-03T01:40:23.438394+00:00 · 全部RF实机窗口结束

最后通信代表external.row38_entry_int8完整链通过，SHA `bfb65a9275ee2efa2c60d22d2d2381b9731771480a442ab79700e96bacf2b271`；窗口713.804秒、exit0、477源码安装核对、服务收尾/隔离end齐全。42次实际新进程复核全部完成，无活动NPU窗口；不再开新窗口。离线流水线逐条核验48条最终链、6项同类别/精确部署代表复用，之后生成L3/台账/census/效果/cfe和第二份原件归档；仍未提前标记P5完成。

## D106 · 2026-12-03T01:44:09.483607+00:00 · 本地代表证据目录长度修正

全42条实际RF链离线再核验通过后，首个代表复用bundle写入触发Windows长路径错误，绝对路径280字符；不是NPU/机制/指纹失败。仅把离线生成目录改为机制名SHA前8位短目录，机制全文及记录内容/门禁保持不变；失败部分目录保留。记录SHA `1e1acfaeb88a106c83fa5c2578fd1b379381ae566f0885ce87232580a2db0846`。按工具故障处理，重新组装/复审原件，不开NPU、不改R6源码及原件。

## D107 · 2026-12-03T01:49:03.718056+00:00 · 48条RF证据链全部闭合

42项实际新进程运行与6项严格代表复用均通过原门禁；复用仅5个视觉变体及原生通信1项，各自原三循环仍独立核验，类别/精确部署/实现身份一致。索引SHA `725e59b41d727eea39a81bc0ff67732e6f885e9d67452e1b67792e9991163e62`。Windows长目录修正已实际通过；完整L3及两份cfe正在由48条链生成，原件归档随后，不提前声称P5已推送。

## D108 · 2026-12-03T01:56:21.304462+00:00 · RF与正式登记闭环

48份完整验收链通过最终RF复核：42次实际新进程运行，6项只在同RF、同类别、同部署SHA条件下复用代表项。L3 SHA `e5c54f679b4a78180a0a60dcc37c32475f56b9dbae705fc506ec6e1b0606571d`。49项状态为48 FORMAL_PASS、0 E0、0不适用、1 V1_CLOSED（alias15确定性不足，原件保留，未导出正式能力）。41行台账、实际目标census、离线效果、两份cfe均已生成。CPU677通过/2既有跳过、无设备安装、Native字节、已选择A/B/C实测、四类安装后dcat路径及负例已核对。P5只打包已验证R6字节，不重建产品、不改历史原件/标签；后续发行提交记录外层包SHA与推送验证。

## D109 · 2026-12-03T02:01:42.910767+00:00 · P5-A独立解压复审完成

核心ZIP25415382字节，SHA `4e284b76dc066877a6f4567163b59bf70810b8a1aba0504952f5d1f7e6e27ee7`。独立目录恢复1319内容地址原件，仅从三个已安装wheel导入审查器，48条L3完整重审通过；449核心文件字节核对。交付索引releases/BLUE-Q38-A2-V1-RF-P5-20261202.md。核心ZIP及其中D108日志副本已冻结，不因外层D109记录而回写。下一步提交发行、创建新P5-A标签并核对远端；完成后立即执行负责人新附加任务，先黄区审视包，再15新口径和R7，33/34不插队。

## D110 · 2026-12-03T02:09:52.293725+00:00 · P5-A远端核对与附加任务启动

P5-A发行12a56f25dfc60639988eabebef48a3d8dc8d9a46及标签已在GitHub核对，452个Git对象与工作树原字节一致。附加任务原文归档p5-followup-task-20261203.txt，生效§9；只对alias15开放新非确定性审查口径。黄区审视补充ZIP blue-q38-a2-v1-p5-a-yellow-review-20261203.zip，SHA `3113fce48d26596efbb7a46e2d87b8760b1f3777571c4a6c36cdf53adf48ee39`；真实输出来自已安装wheel实际A2服务，静态all/class及无会话query单列CPU结果，不声称黄区ELF或免许可已实测。继续alias与R7，演示执行须负责人转达黄区语法确认。

## D111 · 2026-12-03T02:16:23.872022+00:00 · alias审查口径及R7守卫表

只对精确名15.alias_detach取消fault数值指纹相同，保留hit指纹、真实消费者/恢复和每循环效果；新增负例并运行61项CPU通过。R6历史三循环原件按新审查器复审通过，不替代本轮新实机及跨进程。新窗口p1-1796263903904765210，源码清单094cebe…7859d、R6实现2c4d0c83…6755；当前正在运行。P5-A历史关闭记录不改。R7守卫分类见r7-guard-review.md/json；准入/证据按表实施，所有权/排空/KV页面恢复守卫保留。共享单session并发守卫不能简单移除，否则会破坏clean归属；保留C并在文档明确限制。

## D112 恢复未完成附加任务（2026-12-03）

r1.2插话交付后错误结束回合，主任务未完成。恢复核查：跨进程窗口p1-1796264692007701393于北京时间10:31:37正常结束，exit=0，隔离已撤销，原件仍在；不是中断，无需重跑。现在拉回原件按alias15新口径审查，再制作P5-A.1。R7修改尚未冻结或提交，保持与R6实机快照隔离。负责人批准宿主可信request串行排队和既有守卫分类，B8保留并发；纳入CPU和大配置验证。

## D113 alias15重新验收通过 / P5-A.1（2026-12-03）

R6不可变产品源码未改：新三循环p1-1796263903904765210和新进程p1-1796264692007701393已拉回原件。新口径仅精确机制15.alias_detach取消fault logits/hidden重复要求；命中、消费者、八计数failed=0、OFF/health精确、资源零和负例均通过。三循环及跨进程回答文本均变化；cycle0 ΔNLL=3.301651424019724，其余无强制decode保留null和原因。R6原报告的旧审查失败原样留存。完整release_chain审查通过，49项L3生成成功，原48条L3逐字段不变。P5-A.1不声称免许可路径通过；R7继续。

## D114 P5-A.1推送与R7候选准备（2026-12-03）

P5-A.1 -r1标签指向78f8fd7b4388c761194d36037e8cd87debe28d95，ZIP SHA 70b607b5a2858f03393ffbd03c0aad7c2840eb4c3d69d341f7fe2f46096bbe80。49条链独立解压重审通过；Git目录26份文件的换行转换已单独修正，旧标签保留，ZIP不变。黄区审视包保持r1.2，到P5-B再更换为49项。

R7正式注册仅可信部署初始化器安装固定SHA的L3，实时核对软件、硬件、模型、Native与实际导入实现；不接受控制RPC创建信任。范围跟随实际服务配置，保留所有权、真实消费者、排空、恢复等安全门禁。普通宿主请求串行排队、B8保留并发；LM-head正式并发只记归属未知。CPU第一次完整最终行为门禁694项（692通过/2既有skip），随后为打包统一源码换行并追加实时身份观测与打包身份测试，冻结以新的完整门禁为准。Native未改；无许可试点、49项与大配置尚未完成，当前不宣称R7通过。


## D115 R7 完整门禁与试点工具边界（2026-12-03）

R7 源码 9654369e9446231f43670fbdc73c4497152a1696；实现身份 c2bcfb66c43c3f98aea4c1ff23abb566f7f9b46011dcd5b169916239b62b7bd7。完整 CPU 696 项，694 通过、2 个既有研究入口 skip；无设备安装 479 个 Python/JSON 文件核对通过，557 个安装文件映射完整。三个 Native 库和 sidecar 不变。正式登记候选 49 项仅用于可信部署试点，尚不宣称 P5-B 通过。

试点原件保留：p1-1796267223345787472 在启动前因工具 job.env 未允许固定登记 SHA 字段失败；p1-1796267328586600013 在登记前因 namespace 同时包含安装目录和 source/src 被严格身份守卫拒绝。已从 installed-only 启动路径移除 source/src，并在模型加载前验证全部实际导入包的 SHA。p1-1796267815437031370 的两个 rank 已成功安装正式登记，但探针的未登记负例只捕获 ValueError，漏了产品实际返回的 ContextRefused，导致控制 RPC 500；该次尚未注入，不计为通过。现只捕获准确的 ContextRefused/PRODUCT_COMBINATION_NOT_REGISTERED，其他异常继续失败，补了 CPU 负例。三个根因不同，不将它们合并成“同根因三次”；均已撤销窗口隔离。

第四个窗口 p1-1796268155669090731 继续三个无许可试点，所有工具修正与产品冻结身份分开记录。49 项仍须在该正式路径上各跑一循环；源代码语义审查文件只标 SOURCE_REVIEW_ONLY_NPU_PENDING。黄区审视包仍保持 r1.2，到 P5-B 统一更新 49 项。


## D116 R7 试点产品根因修复与六路径无设备预检（2026-12-03）

第四轮试点 p1-1796268155669090731 已结束并撤销隔离。两个 rank 正式登记安装、三项未登记负例均通过，但持久 provider prepare 失败：R7 授权复核读取 provider.mechanism，而既有 v2 协议不要求实现此属性。该错误发生在注入 dispatch 之前；记录为产品缺陷，不算通过。最小修复仅在 external_persistent_runtime 的可信工厂报告保存已选择机制名，deployment_authorization 按该值及固定登记 SHA 复核，不改变计算、租约或恢复。原件 SHA 186f1c1debc5a0129835ce5351c5e5a9b3be8e6b24f9d53eb63f5d5a718b214f 保留。

修复源码 452a880d9c474b06c42d46bb9891e86976448e43；新实现 SHA 00c1969cc4fabaa4ccc0a7d061e16b77b170ff28b23d80be542dde6175cbc65f，安装运行时 SHA d9e7fe4e178fbf4818237116f45d22c6b9e5b22e92034edb626035b82643df56。完整 CPU 700 项、698 通过、2 个既有研究入口 skip；无设备安装 479 文件通过；三个 Native 与 sidecar 不变。旧候选 c2bcfb66 不发布为最终版本。

按负责人最新要求，文本、B8、8K、视觉、通信和大配置六条实际启动工具/探针已在无设备、无模型 CPU 容器完成预检。检查 job.env 白名单及坏 SHA 负例、installed-only namespace、正式登记固定 SHA、结构化异常 exit4/内部异常 exit5、三张 64 像素规则图片 SHA、第38行16 token、大配置8192/seq4/6token。预检仅截停在模型进程启动边界，不冒充 NPU 验收。结果 r7-startup-preflight-final.json，文件 SHA 744e10ea9920c30959ffe5cadd9d2fd7dc516398212756403f8cb6f17b4cf3a8；正式登记候选 SHA 6ed9aad8af2c09af0683677732487e8812c4d190a802dd8e6b2d96cbe368c2d7。

新试点窗口 p1-1796269600721779838，源码清单 952c828fc92738232df0aede5931d6b2bb9d0f07e9e3358e2e4a7abf732243b2，使用新安装候选，仅运行 row2、外部输入 gain、18 三项。试点通过后立即启动文本36，不等待其他 profile 工作；其余49项、大配置和P5-B继续，不在该里程碑结束回合。黄区审视包仍保持r1.2，P5-B再更新49项。


## D117 外部 v1 正式 binding 被静态名单漏查（2026-12-03）

窗口 p1-1796269600721779838 的 row2 已完成 baseline/fault/OFF/health，停在待服务收尾；第二项 external.module_input_gain 的 prepare 在两个 rank 均拒绝 EXTERNAL_CURRENT_ACCEPTANCE_PERMIT_REQUIRED。首次失败为公共准入缺口：deployment_acceptance_report 仅对 SUPPORTED 静态公共名单查 ContinuousBinding，遗漏外部 v1 和命名代理已绑定的正式身份。不是未安装登记或许可，应当保持无许可。修复删除该静态过滤，改由 current_binding 原有的严格类型、worker/model、进程线程和组身份检查决定是否存在有效 binding，再走原有正式身份核对。未登记与身份漂移仍拒绝。影响准入报告查询，计算、区域寿命和恢复不变；正常旧公共路径相同。按§5自主修复，最终49项均走新正式路径，不沿用旧候选结果。

失败清理还发现工具 recover 无条件 remove_permit，导致 BLUE_ACCEPTANCE_PERMIT_NOT_BOUND。工具在 formal 模式改为前后逐 rank 核对 PRODUCT_REGISTERED、permit_present=false 及登记 SHA，不发送许可移除 RPC；验收模式仍保留移除。原始失败报告 SHA cd93f53b15af69ab89cc8721289b9fa7df003327c5d4f102c9cde899589c39f0，窗口 exit1、隔离已撤销，未启动文本36。row2 不提前登记通过。

源码 11d37e5192ad8630b6e9f06363bb9ab43ea0c32e，新实现 SHA 1d79ef9f6f404f8fd9cd04321daffe52c4481f7bf30c360a1005153db1b12fad，安装运行时 SHA 401f42f65cff2532f46990208c36671958b014e8841cee86e371375f1a77d7ef。新增真实准入报告/外部工厂关联及未登记拒绝回归、正式失败清理无许可回归。完整 CPU702（700通过、2既有skip）；无设备安装479文件通过。对R6字节比较659文件不变、23文件经审查改变/新增；三个 Native 不变。只更新候选，不打P5-B完成标签。继续重新试点，通过后立即文本36；此前两个产品根因分别为v2可选属性和v1静态名单过滤，并非同一根因反复三次。

D117续：新候选六路径无设备预检再次全部通过，r7-startup-preflight-11d37e51.json SHA cd697907629be826a865bdff10b6a42d024f1d70cbefcc8260b710b5c076318b，实际安装运行时401f42f6…d7ef。正式登记文件SHA827593faeead716a6129d5e14fb29825461ed1899924f0d15be62e20c3ae090a。新试点p1-1796270936990519125，源码清单4029ebdcd43f9ca3bc7c943323fa215120cd3706cb05f076a42dc96a834f9959。队列状态持久化在evidence/R7-sequence-11d37e51-r2/state.json，逐窗审查通过才推进；试点后立即文本36。

D117工具补充：在试点运行期间核查五类正式收尾字段，发现B8调用formal_audit后没有保存返回值。仅工具追加effect_cleanup字段；review_r7_window对文本逐项formal_after、B8/8K effect_cleanup统一核对双rank无许可和相同登记SHA。缺失、少rank、混入许可、SHA漂移均拒绝；test_formal_probe 5项通过。当前运行试点不受影响，后续B8窗口使用补齐工具；候选产品1d79ef9f不变。


## D118 无许可三试点完整链通过，立即启动文本36（2026-12-03）

新候选11d37e51 / 实现1d79ef9f的试点p1-1796270936990519125正常结束，exit0、隔离撤销。row2、external.module_input_gain、18.api_half 三条真实原件链均通过已有最终发布门禁，review.json SHA fff014bb020b3a58fa90044a5f61d1e61d1cb3a7237d3c2dc76f584be76c2430；真实消费者、逐rank计数、完整logits/hidden/hit精确等价、OFF/health及资源清零、前后无许可审计全部闭合。前述v2/v1准入缺口均已实际越过。

不等待其他profile预检：队列已立即启动文本36窗口p1-1796272058178677907，全部使用同一候选、同一正式登记文件。六路径预检已完成。本轮为每项新单循环，不用三试点替代文本计划里的对应项；之后B8、8K、视觉9、通信2、大配置dcat、P5-B继续。当前只标试点通过，不标49项全部通过。


## D119 P5-B 登记保持实际测试 authority，离线汇总不提前授予资格（2026-12-03）

文本36仍在p1-1796272058178677907运行，不改运行快照。提前准备assemble_r7_records和r7_frontend_binding：只有五窗口36+1+1+9+2全部完成、隔离撤销、完整链复核通过，才生成49项L3/台账/census/效果；未齐时在创建输出前拒绝，已用当前运行状态实测该负例。

正式authority保留实测文件SHA827593faeead716a6129d5e14fb29825461ed1899924f0d15be62e20c3ae090a，不在收尾时重新编译成未实测的新身份。最终frontend在复核完整链后，逐项关联实际capabilities中的admission_record_sha256及前后无许可审计。普通能力有显式rank；持久能力原capability字典没有rank，冻结的PersistentProductClient.capabilities已逐个按完整Worker身份匹配广播回包，离线工具同时核对scalar的worker_identity和workers，并明确记录此来源，不给原件补rank。三项试点原件token均一致；4项新CPU测试含混模式、缺rank、SHA漂移、Worker身份重复和跨机制借用拒绝，配合已有formal_probe共9项通过。

大配置工具另存baseline/fault/OFF/health的实际API响应与每个故障响应的choices比较；必须有可见API差异及OFF/health精确一致，不能只凭布尔摘要。该项为工具取证补齐，正式产品仍为11d37e51/1d79ef9f，当前文本运行不变；大配置尚未启动，不冒充已通过。黄区审视包仍等P5-B统一更新。

D119续：P5-B打包准备从Git提交11d37e51读取682个blob，逐个核对当前实现清单SHA后生成源码ZIP（c4ff6360a71280ca2e55c0120a33c4e9bf1979442d5bc0c19f9b2bb49741fe0c）；三Native与sidecar/构建回执原样复制并复核，记录P5-B-R7-artifacts-preparation.json，qualification_granted=false，仍等实机。独立大配置审查器新增2项CPU测试，必须原始响应恢复一致、故障响应不同、两请求确实曾同时排队、逐rank无许可和命令退出码/SHA吻合。

启动类负例补核：B8的非串行金丝雀使用product_control_reply并核对PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1；正式缺登记由ContextRefused捕获并核对确切码；8K site_negatives的threshold=512及True实际CPU调用均为RuntimeError/ROW6_ONLY_REVIEWED_4096_THRESHOLD，与探针捕获一致。未改已运行探针。新效果表明确区分本轮R7单循环测量与历史teacher-forced标量，当前没有重采的ΔNLL/PPL保持null/原因，不能借历史数字冒充本轮测量。

## D120 P5-B 便携复审与验收前端身份（2026-12-03）

实机文本窗口继续，当前产品682文件身份不变。提前准备打包器及独立解压复审器：必须先有五窗口49项完整链、相同实测authority及大配置收尾证明，才允许生成P5-B。大型内容寻址原件汇总为D盘ZIP，Git仅提交核心包、原件索引和SHA；不建立归档仓库，不删除历史原件。持久计数保留原始“事务”单位，不能写成模型调用数；changed_elements独立呈现。

旧R6验收前端与新R7正式会话的部署摘要不能混用。保留P5-A.1验收文件原字节，明确历史来源；新增独立只读工具bind_acceptance_frontend，使用现有可信session的handshake/list生成当前验收前端，qualification_granted=false。它拒绝正式mode、admission token、混合或未知capability，不安装许可和provider；新组合仍须独立验收许可。仅离线交付工具/文档新增，正式Runtime、机制和本轮运行快照不改。

新工具3项CPU测试覆盖未完成manifest拒绝、路径逃逸、原件篡改不可覆盖、正式authority不可借用；与frontend/大配置审查测试共9项通过。完整产品CPU仍以11d37e51的702项门禁为准，工具测试不冒充NPU结果。

## D123 R7 B8 离线复核入口修正（2026-12-03）

文本36项已完成本轮无许可单循环，36条完整链全部通过。B8窗口p1-1796283877878333419于07:54:52 UTC正常结束、exit 0、隔离撤销；原件是product_http_batch.json，队列误用product_http.json导致离线复核停止。只修工具中的明确文件名与可恢复队列；不改产品、原件或冻结身份，不重跑试点和文本36项。新增2项队列测试，与既有formal_probe共7项CPU通过。恢复时保留旧失败日志、明确本工作树PYTHONPATH；既有B8原件重新复核通过后才继续8K，后续仍为视觉、通信、大配置、P5-B。

## D126 · 2026-12-03 · P5-B最终闭环

49项R7无许可新单循环全部通过，最后大配置18/row14的双请求排队、6-token效果、OFF/health和负例亦通过。发行包解压后用独立安装wheel复审49条链和1188原件通过，产品源码11d37e51不改；正式authority827593fa…保持实测字节。ZIP SHA 6cabc67cdbe4330823ce42222737fc93aa402ffacd6d8a99edbc1942e95d1b3e。原件只归档D盘。推送后直接继续B.1，不再索取黄区六条命令证据。

## D121 旧版 CFE 与未验证环境独立开发（2026-12-03）

按负责人附件 b0ed9829 及 5e85f72f，49项正式单循环及大配置/P5-B队列不变。新增工作隔离在 codex/blue-q38-unverified-20261203，不向正在验收的安装候选写入代码。P5-B.1 顺序为旧版 CFE、未验证环境准入、可选效果测量包；21:00以完成CPU测试为开发范围截止，未完成的移到P5-B.2，不拖延P5-B/P5-B.1。P5-B.1实机窗口在P5-B之后，合并正常路径、测试专用910B3登记路径、三项测量工具验证；不重跑已完成49项执行路径。

旧版CFE以黄区.87集成构建669d6dd83e00440c9d7b09bf663215d9c7666cbddd9c7fa48aa48369d946be73为基线，黄区自行修改cfed.cpp。蓝区已执行49项×四动词×有/无会话及目录/负例，共450/450参考用例；实际调用dcat-compat与registry，传输为CPU夹具，不能充当黄区ELF或NPU证据。发现show额外参数原返回5，隔离分支修正为2。merge_cfe三个测试通过，原有字节保留、冲突拒绝、--check只读。

未验证环境与技术适用性分别记录。硬件/驱动/固件等差异不能授予正式资格，也不能整体拦截无关能力；源码、签名、Native CANN/ABI、目标缺失逐机制拒绝，安全守卫不变。新增只读判定模块5项CPU通过，目前尚未接入产品，不把CPU通过写成已交付功能。正式资格仍只有经验证的910B4/CANN9.1/0.26组合。效果测量工具为独立可选包，不因测量修改三个产品wheel；历史指标比对须先证明题目、参考token、工作负载和数值条件相同，不修改算法凑数。

D121续：隔离开发线已接入v2登记的逐机制只读技术检查、环境差异、status/audit和前端展示。v1冻结登记行为保留。完整CPU于2026-12-03通过735项（733通过、2个原有跳过）；cpu-1796283292649286100.json固定1134个输入文件SHA，核对当前这些文件无后续变化。该结论只是本次CPU快照：技术审查manifest、两个模式的A2冒烟、无设备安装及最终打包尚未完成，功能尚不交付。

## D122 测量题组与旧表精确对照（2026-12-03）

负责人明确选择“验证先用原4题，8题另列扩展测量”。因此三项（18、row14、module_input_gain）的验收对照使用原4题、相同前缀/位置/参考token及原算法；8题是独立扩展测量，题组manifest/SHA和汇总分开，不能把8题汇总与4题旧表强行比较。数值不一致先定位，不修改算法凑数。可选包暂未接入实机，不冒充已完成测量。

D122续：独立可选包默认validation4，extension8另列清单SHA及汇总；原统计模块只替换导入命名空间或逐字节复制。已完成16项CPU测试（含Linux真实SO_PEERCRED、逐位置原算法精确对照、单rank观测失败仍关闭故障、未绑定不disable、内存清零）。在124无设备/无网络容器安装原三个产品wheel加可选wheel，574个文件逐字节一致，16/16通过，无跳过；记录optional-effect-install-r2.json。该记录是独立包安装与CPU证明，不是A2效果实测。可选wheel SHA 6fa324619258845b448349b24e6ffbc20dda2da860ef368e384946927e61b24b。

D121续2：追加49行0.26/0.30技术适用性预判，所有行明确forecast_only，不授予黄区资格。旧CFE参考矩阵在当前前端修正后重新执行450/450。补测未验证会话持久化不借用正式L3字段；修正bound method审查按类上的同名属性核对，拒绝不同实例包装。该轮相关31项CPU通过；完整CPU快照735项不冒充这次修改后的全量门禁，冻结前仍须更新。


## D124 · 2026-12-03 · P5-B.1 蓝区模拟旧版入口与分段测量

负责人附件 1a74627a 替换上一版 P5-B.1 安排，P5-B 队列和产品冻结身份不变。
蓝区提供名为 dcat 的模拟入口，复用 dcat-compat，CFE 固定在入口同目录；PATH 包装通过 DCATPFI_VENV（默认 /opt/dcatpfi/venv312）选择环境。它不是黄区 ELF，固定控制台文字尚待可选文字回传；只比较已报告的命令语义和返回码。
黄区文字原件 SHA256 1eff5e157dd8c9a398cc2649c1b8ca35e31368bc3bdd790f2f14fb47bc3801da；报告的补丁 ELF SHA256 8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8。未在蓝区执行该 ELF。
独立测量包改为 baseline / measure / report，不调用 enable、disable、detach。故障生命周期仅由 dcat 执行；测量失败仅释放自己的 hook 和内存，demo 的独立清理保证仍执行 clean。baseline/repeat1、fault/fault_tf、off/health 数学定义不改。默认原4题4token；8题单列新测量。旧 run 自动控制接口撤销。
黄区实际身份加入 CPU 用例：910B3 / 26.1.0 / 9.0.0.6.200 / CANN9.1.0，量化描述 d3725f719225567a6cd0fd3e340860082e36c3643dfe0f32d64e3172547bf793，索引512d41c5403b1fe0a65861ffe70da9a84a1e93a534e132fd31a01fdc32844ae9。保持 UNVERIFIED_ENVIRONMENT、qualification=false；不改真实 A2 观测值。
P5-B 完成后，B.1 合并窗口用 TP2/eager/8192/seq1/batched8192，先正常18、row14，再测试专用910B3参考登记；三项原4题测量和三行dcat完整演示。32–64token为正式服务可运行范围的演示，超出历史4token资格范围必须保留 OUTSIDE_VALIDATED_RANGE 提示，不扩写旧资格。截图由负责人运行 demo.sh 与 script，蓝区只在拿到真实截图/记录后编索引，不合成验收截图。

## D125 · 2026-12-03 · 黄区六条输出已闭合，B.1 启动预检

附件 acda1568 的六条命令证据已足够，不再索取黄区输出。相同 P5-A registry / acceptance.cfe / acceptance-l3.json 且无 DCAT_SOCKET 时，六条命令 stdout、stderr、退出码逐字匹配；实际 Linux shell 入口总计213/213通过（legacy-entry-actual-r5.json）。旧参考矩阵452/452。P5-B.1 不删新registry的范围警告以伪装成旧版本。
分段测量已取代 D122 早期自动控制原型。optional-effect-install-r3.json 为当前独立wheel的17/17 Linux验证；它从不enable/disable/detach，失败只清理观测器，故障clean由独立dcat调用负责。当前wheel SHA 1b6a0531f5fb3b924a42d96af593c9ee858507fba0db5e453729f7d6c5e7e81b；r1/r2不作为最终可选包。
产品候选 f3268027 的全量CPU742项（740通过、2既有跳过），无设备481文件安装一致；B.1窗口脚本进一步在无设备Linux做导入、三个配置、宿主shell与安装来源预检（b1-harness-preflight-r3.json）。无设备测试关闭Torch设备后端自动加载仅用于CPU导入，不带入NPU窗口。
普通与持久机制的deployment SHA不同。沿用现有单会话单deployment契约，三项共用同一推理服务但分别绑定product-18.sock、product-14.sock、product-7.sock，宿主按演示行设置DCAT_SOCKET。可信服务使用共同锁和全局active检查保持跨socket互斥。没有修改产品会话协议、准入或恢复。
start_b1.py 只在读取 P5_B_DELIVERY_VERIFIED 且49条证据链通过后允许启动。实际执行仍在P5-B推送后。当前B.1工具预检不当作NPU通过；独立review_b1.py要求两模式无许可、全rank恢复、宿主命令原件及三项原4题的逐位置精确数学对照。回答异常要另看真实文本，不把“文本不同”自动判为答错。

D125续：最终工具预检 b1-harness-preflight-r4.json 通过，四个真实配置、481个安装文件一致。可选wheel更新为r4（SHA 30cd4e01c014459148a3a15c3daa084e18a85008224357dea38dcc8eaebf55ca），Linux无设备19/19通过，原三个产品wheel不变。原件实际包含8题，第14行还带固定1至89数字前缀；新工具保留此前缀，仅抽取原件P1至P4做比较视图，原件和数值不改，不拿4题汇总比较8题汇总。演示第18行选已有variance_under4，以历史乱码为选例依据，本轮仍须核实；正常/未验证准入冒烟仍为api_half。新增第四个socket product-18-under4.sock，保持同服务跨socket互斥。

D125续2：首个B.1设备窗口 b1-1796289887312423859 在Worker初始化因独立启动脚本遗漏CANN Python路径而失败（acl导入缺失），未进入注入测试；原件已保存，隔离已撤销。修正工具调用R7同样的set_env.sh并保留CANN PYTHONPATH，预检r5实际执行同一环境函数导入acl，481安装文件通过。产品源码、wheel、Native不改。传输占位符和本地启动记录两个工具错误亦修正；新增2个CPU回归。第二窗口 b1-1796290607010765969 使用固定源码清单bec77cad508f1403222dee1229ae31e197945b4a772b7555469ca32432599a42，不能沿用首个失败窗口作为通过证据。

## 2026-12-03 B.1 启动诊断与工具修正

P5-B 已独立解压核验并推送标签 blue-q38-a2-v1-p5-b-20261203-r1（发行 c3d9e5e9）；继续 B.1。B.1 前两次启动分别暴露工具遗漏 CANN PYTHONPATH 和技术目标审查无法遍历 fused q_norm/k_norm 别名，均未注入。第三次只读诊断原件 b1-1796291550268190138 证明仅18三档各64个目标失败、两rank一致；其余目标检查通过。审查工具现从注册的 Attention 父模块沿 fused.q_norm/k_norm 的原属性路径遍历，仍校验源码SHA、方法身份和签名，不删除目标、不放宽守卫。产品候选 f3268027 与机制字节保持不变。

最终验收使用独立固定快照；旧失败记录保留。负责人演示另起新Worker，只提供真实服务、环境文件和脚本，不生成截图。交互窗口55分钟，结束或超时都执行现有清理及隔离回收。

### 同日更正：fused 路径是事件标签

窗口 b1-1796291987411751416 进一步证明 fused 不是模型属性。核对 fault_injection/sites/norm18.py 第21–25、60–67行：机制将融合算子两个输出命名为 parent+.fused.q_norm/k_norm，仅用于事件统计。上一条关于“原属性路径”的解释不成立，该轮仍在注入前拒绝，未授予资格。工具现将这两个事件映射到它们共同的实际 Attention.forward，并沿用机制现有 ATTENTION_SHA、算子 schema、输出和消费者守卫。不是跳过融合站点，也不新建虚拟模块。产品文件不变。

### B.1 前端登记视图字段修正

窗口 b1-1796292340265348259 两rank的49项技术审查全部通过，四个产品配置和能力检查通过；随后演示宿主错误读取 l3.range，抛 KeyError，在故障开启前结束。真实范围在 environment.range。新增纯函数 frontend_entries，保留历史 validated_range 与实时 range 的区别，不修改输入登记；未验证夹具仍不生成正式L3条目。新增两条CPU检查，无设备预检扩展到全部49项真实登记结构。修正仅在实验工具，产品候选和机制文件未改。

### B.1 宿主 HTTP 工具冲突

窗口 b1-1796292783669879824 的 list、未知机制和带参数负例已分别返回0/4/2，但第一条基线请求被工具函数 http 遮蔽 http 模块的命名冲突阻塞；未开启故障。已改为显式导入 HTTPConnection，并在无设备预检新增实际 Unix socket GET/POST，不只检查 import。六个B.1工具文件的顶层导入/函数同名冲突扫描为零。旧窗口原件单独保留，不能拼接成完整通过。

### B.1 宿主 curl 兼容与独立恢复审查

窗口 b1-1796293332955046554 的正常18、row14完整冒烟均通过，双rank计数分别644/64，消费者和恢复完整，OFF精确且审计归零。随后demo脚本在首次32token基线前被旧版curl不支持的--fail-with-body拒绝，未进入三个效果演示；整窗仍记失败，不当作最终通过。原件归档SHA为586f7458f48af842db55a727a6077f6d0c2bcfbbd116380bf214fed718aab509，隔离已撤销。

仅修演示脚本，改用--write-out检查HTTP状态，正文保存到原输出文件，连接失败保留curl退出码。无设备Linux实际Unix socket的成功、HTTP500及连接失败均验证；预检b1-harness-preflight-r11.json通过，481安装文件一致。新窗口b1-1796294129119685775使用源码清单8c0b0e19bd0c7504d04cbaabedee85b1f143fabd61f8ef4a45bdb1de7ed66b1f。产品候选f3268027未改。

独立离线审查追加每次关闭的双rank八项计数、真实消费者计数、三项恢复结论；changed小于applied允许，失败数、漏rank或未恢复拒绝。这是原件审查加强，不改变本轮设备执行和产品运行时。

### B.1 多请求证据超限

窗口b1-1796294129119685775实际复现18.variance_under4乱码，原4题fault与fault_tf测量完成。但9个请求的status原始回包28,587,023字节，超过公共CLI的16 MiB限制；query与clean前置status均拒绝，故该窗口不能记为通过。随后宿主直接调用现有标准disable/detach，三项恢复全部成功。原件归档SHA dd5262785a8b5d0c57e6aa228794871a8a51bc20a21cc8e84c8a32105f85c384，隔离已解除。

只修改演示宿主传输工具：先保存完整原件，再将逐站点/区域/读取者/方差逐元素明细投影为SHA引用，保留全部请求、rank、八项计数和控制结论。真实原件离线复核显示，最大status/disable视图217091/261330字节，均低于原16 MiB门限。list/enable行为不变。产品候选与机制不改。预检r12只验证了初版数组投影，不作为最终证据；r13使用补齐norm_variance_effect的最终快照，源码清单ed32839c7b5a88a4b68c856404ee12590d09beded487dda0d1ceec543e05200e。

### B.1 测量控制trace独立归档

窗口b1-1796295241341692635证明上项CLI修正有效：under4乱码、query、clean、健康回答恢复均已完成；随后测量报告重复携带大控制trace，触发独立32 MiB上限EFFECT_RESPONSE_BUDGET_EXCEEDED。该窗口仍记失败，原件SHA 44ec0209734fe42bc03e42588f220f5f187c64fcecfc65389d573a015f906b0b，未给最终资格。

在演示宿主新增ArchivedMeasurement，只把控制trace完整落盘并以SHA引用返回；record/summary仍是原工具对象，无重算、舍入或数值变化。失败时保留首次错误和清理结论，完整trace也落盘。原三个产品wheel、可选测量wheel与机制文件均未改。最终CPU755项（753通过、2既有跳过），无设备预检r14通过。窗口b1-1796296136747011229使用源码清单fa97ebe117c19e1c2e01ccf2b1a0df78a5d3d8d4eea74b619f67947f1ec91057；该窗口运行快照不改。

### B.1 参考宿主与持久快照边界（12-03）

负责人批准控制状态、证据、会话归档分离。普通 status 使用现有 cursor；持久 query 没有分页，不改 Worker，明确保留 Worker→宿主临时全量快照增长限制，v1.1 再加 cursor。新增宿主程序和前端桥接，不改变四个 wheel、故障实现和 Runtime。

旧持久 disable 确认先调用 status；参考宿主关闭流程去掉这一全量 query 前置依赖，沿用已有排空、字节恢复、租约释放、金丝雀检查。disable 回复中新到达的模型失败仍按真实恢复证据判 A/B/C，C 保持隔离。query 达到配置预算70%提示，超限结构化 exit5，clean 不受展示预算阻断。明确这不是底层传输无上限的保证。

新 CPU 门禁764项，762通过、2既有跳过，记录cpu-1796298237517795800.json。8×1000请求测试回包约6.7KB，保留32条摘要，证据8000条落盘，实际调用原 ProductClient 的累计恢复门禁并关闭；覆盖超限后clean、单rank B恢复、C隔离、未知rank不补零、归档保护。无设备安装参考预检r2通过。A2新窗口b1-1796298194996336863，源码清单e83a5fd2488da5aff895ed22e154dde9b8382534b090117b0b56dbf8a8f2c44c，安排18和row14各31请求、row2/12/21/40各5请求，以及原三案例与未验证环境回归。尚未得到新窗口结果，不登记通过。

前一演示窗口完整成功并已独立审查：三个原4题测量分别64个位置全部与历史原件精确一致；18确有乱码，row14和module_input_gain的数值变化不冒充这道演示题的回答异常。原件SHA 7ae7d10e7b588ec7d1963417ca67517ef2527601d1276e9b66dc873f51fdfef8；该结果不代替新增参考宿主实测。

参考宿主边界检查追加：全rank确认空cursor是正面的零写入证明，未知rank仍为UNKNOWN；持久poll失联也把旧计数标为UNKNOWN；自动B恢复的归档延后到实际分类完成，随后clean只关闭已恢复会话，不重复恢复。最终CPU766项（764通过、2既有跳过），记录cpu-1796299170860456300.json，无设备预检reference-r4通过；待测最终清单4f317c0dcf2fc9463d06b141667bfa9fc602f4dfff8c7640582a269e27a8ca0d。r2参考窗口继续保留为开发证据；最终交付必须与r4实测源码匹配，不能将旧快照结果改名复用。

开发窗口补证（20:14）：18与row14各31请求通过关闭、精确恢复和零资源审计。row14会话归档8d7a7fdf6172a7e05d8efa426c015d858fd0661a40ee1be90ae3d7afbd24336f已独立下载核验142条完整记录及各段SHA，两rank各1984次应用/消费/恢复、failed=0。最后query快照约3.98MB/rank，disable回复约7.96MB/rank；增长报告单列关闭回复大小，不能把query预算当作完整恢复过程的内存保证。r2仍只作开发证据。

最终CPU的8×1000合成测试实测query为6508/6548/6619字节，保留内存62394/71403/73831字节，8000条记录落盘。原件收集器改为流式传输、流式安全解压，避免把完整取证归档同时驻留在内存；离线核对正常SHA及路径越界拒绝通过。此改动仅在结束后收集原件，不进入NPU执行路径。

增长统计修正（20:29）：实测disable回复包含恢复证据，约为最后query的两倍；这不是另一个用户请求。仅调整参考宿主max_growth更新条件，disable的实际字节数仍保留，不能把关闭回复增量误算成请求增长。追加回归后完整CPU767项（765通过、2既有跳过），cpu-1796300830198951100.json；无设备reference-r5安装检查通过。最终待测清单改为29ca269319a02498f38cb3494fb4595098a62737ef864f30ffb9c578d9eaeaa2，准备包SHA d7b8b6f6fa8d00158ff7d04d44cf2418d6c666657f568a86e584c78834b039eb。未启动的r4不作最终证据；Worker与四个wheel未改。

最终窗口启动（20:41）：源码ecaf7d6d已推送，使用上述reference-r5快照启动`/home/dcat-q38-full-20261201/b1-1796301648399998793`（控制器1928518）。先确认开发窗口容器已退出、isolation_removed=true，未重叠占卡。开发窗口六项连续请求、三演示、未验证两项全部完成；三演示各64个历史位置精确一致。最终窗口额外覆盖18/row14零请求关闭，仍需完整独立审查后才冻结交付。


### B.1 最终原件复审与新交接顺序（12-03 21:43）

最终reference-r5窗口已退出，isolation_removed=true。源码清单29ca269319a02498f38cb3494fb4595098a62737ef864f30ffb9c578d9eaeaa2，完整原件归档SHA d1b913770007e493724fe4820cba0be97e9c6dcd502c8e51b6aeabcf16beb03c（75,856,073字节）。独立复审正常13次关闭、未验证2次关闭；18/row14各31请求、四种持久类各5请求均通过。三个原4题测量各64位置精确一致，18乱码；row14和module_input_gain只作为NLL/PPL数值展示。没有负责人截图。

按新附件035e8c07：P5-B.1打包前只补金丝雀和msprobe使用文档，不改产品代码；发行后合并回codex/blue-q38-a2-full-20261201并保留unverified历史分支。建立yellow-handoff/LATEST，先NOT_READY；交接套件在蓝区无设备检查和A2实跑T0至T7、回滚通过后才READY。截图服务今晚不启动，明早等负责人确认。P5-B.2排在截图之后，不能提前改动本包。附件未含其引用的T0至T10具体测试表，已请求表的存档路径；套件其他部分继续。


### 12-03 夜间计划与截图隔离

P5-B.1标签已推送，交接LATEST保持NOT_READY。负责人已确认夜间持续执行：按窗口检查/home至少15GiB，单窗最多7200秒，截图服务等明早确认。套件蓝区实跑入口固定独立/opt/tool_0113_kitcheck/dcat、/opt/dcatpfi-kitcheck/venv312和独立socket，绝不写截图目录。截图12文件before-kit检查通过；after-kit、before-morning-demo各再核对并写状态。释放入口sh /home/dcat-overnight-20261203/release-cards.sh，保留全部原件。

套件r2无设备安装和T0–T10空跑通过，6项CPU通过；实机窗口kitcheck-r2已启动，不能提前标READY。P5-B.2仅开发候选，49项TP2技术约束不放宽，TP4逐项报告未验证而非bootstrap整体退出。准入/既有Qwen/模型选点等24项CPU通过；49实际目标与v1 census逐项一致，不声称新增模型实机通过。

### 夜间套件优先与两次启动失败归档

按负责人最新要求，B.2、v1.1、语义选点及普查开发暂停，已有 CPU 候选保留；套件 A2 完整通过并将 LATEST 推送为 READY 后才继续。状态文件由远端阶段/窗口记录持续同步，保留失败，不用后续成功覆盖首次失败。

kitcheck-r2 在 Native configure 被 PRODUCT_NATIVE_LOADED_CANN91_UNPROVEN 拒绝，尚未注入。实际启动原件证明 P5-B 和套件 r2 都使用镜像 overlay 中的 CANN，差别是 B.1 环境准入新增蓝区真实已加载映射检查；不能把旧 P5-B 结果说成通过了这项检查。套件从固定 image ID 复制两份 CANN 原字节并只读挂回原路径，无设备证明映射身份通过；产品和 Native 注入库不改。完整说明和 SHA 证据在 yellow-handoff/p5-b1/overlay-runtime-note.md、overlay-comparison.json。

kitcheck-r3 的 CANN 映射和 Native 配置通过，随后旧安装探针写死 /opt/dcat-rf，把实际 /opt/dcat-kit-site 误报为导入遮蔽。新增套件专用探针，正常安装目录通过，错误目录结构化 REFUSED，未放宽产品来源校验。r2/r3 均回滚成功、CFE 恢复、隔离撤销；after-kit 截图冻结 12 文件 SHA 不变。

套件 r4 已无设备空跑通过，安装目录正例/错误路径负例通过，6 项套件 CPU 通过；320 文件在 Git 提交与 ZIP 中逐字节对齐。提交 2f5217b4，源码清单 SHA 15abc8a96cebba8a005e3c53e094427180687e8dd82869d294e6078f4a807bc7，窗口 kitcheck-r4 正在 A2 实跑，不能据此提前标 READY。

r4 后续结果：Native configure 和双 rank 安装来源证明均通过，481 文件与冻结产品一致；全项能力查询仍正常返回，但启动工具写死的660秒预算到期，报 KIT_READY_TIMEOUT，未开始 T0–T7。已回滚，CFE 恢复、隔离撤销，after-kit 截图12文件不变。r5 仅将启动等待上限改为2400秒并受总窗口预算约束，保留全部能力查询；未更改产品文件或延长7000秒设备窗口。新增预算边界测试后套件7项CPU通过。r5仍需独立完整实跑，不拼接r4结果。

### 黄区套件 READY 已推送，恢复后续夜间工作

套件r5完整通过host_setup、start_service、T0–T7与rollback。36项当前文本profile可用，13项按预期明确不适用；under4产生乱码，row14与module_input_gain产生数值变化；三项均OFF精确、资源归零。T6返回码完整符合0/4/2契约；T7连续30请求，query7042字节，关闭与健康恢复通过。容器exit0、未OOM、CFE恢复、隔离撤销。after-kit截图12文件SHA不变。

独立下载39747384字节完整原件，归档SHA 6e71c33d6d2772ea24b013efc5a5616cbd6135e8a34eb1e0c2fd04c79107ee55；本地重新核对425份阶段证据、49项命令、负例及恢复通过。套件ZIP SHA f10dfa70930dcc75e99fb83c4a4088e7f9c721bfdc4514d337fe48f0aa725e02，320文件与Git逐字节一致。交接分支717a3579已推送，远端指向已核对，LATEST为READY。主包与冻结截图未改。

按负责人“READY之前暂停”的条件，现恢复后续范围冒烟及只读普查准备。B.2仍为CPU候选，不发布；截图服务仍等明早负责人确认。新NPU窗口仍检查/home至少15GiB、隔离仅卡2/5、单窗不超过约2小时，结束即释放并更新状态。


### 夜间套件 READY 后续：范围与只读普查

READY 已推送核对（717a3579；状态更新71a4ba95）。恢复负责人确认的后续开发；B.2 不发布、截图不启动。范围代表按类别＋冻结部署身份生成20项（文本13、视觉4、B8/8K/通信各1），每项分别长prompt、256token、两个并发请求；仅观察，不改资格和产品门禁。窗口失败保留原件，已完成场景不重跑。无设备预检r1发现Native加载日志混入JSON，已由工具改为唯一标记提取；r2三库符号与安装目录导入通过。最终工具r3还加入B8排空后的poll和断点，重新无设备验证后再启动NPU。


### 夜间范围窗口与后续工具分离

文本range-text-r1继续使用已预检r3工具（源码ZIP SHA 85b4a641806eebadd2defdd50be0d2d045fd660f7971dfbe66ad0aa9de955743）。未来非持久profile的工具r4仅增加“有持久项才finish”并填明通信Native路径/SHA，避免把工具收尾或环境缺字段当产品失败。r4另做无设备预检，仅供后续新窗口；不修改正在运行的r3，也不改产品/冻结套件/截图。队列每窗口≤7000秒；本任务停止入口会通过账本同时停止队列及当前控制器，保留原件。

### 12-04 00:02 后续窗口工具与 B.2 宿主候选

night-tools-r4 无设备检查通过：20代表项可加载，安装目录来源正确，三份 Native SHA/符号通过，未挂设备、未调用 Native 函数。ZIP SHA 61be025597e385427b7611f4f60ccd47ebcd525c6c4bef61896dbe129c6f2e5d。等待队列切换为 night-queue-r2（PID3387810），只影响未来新窗口；range-text-r1 推理服务、r3 工具及隔离保持不变。

B.2 继续只做 CPU 候选。新增宿主 availability 汇总原型，验证全部 rank、完整机制清单、跨 rank 结论一致；模型 readiness 与故障能力数量分开。6项 CPU 通过，包括 TP4 全部不适用时不误报模型不可用、缺 rank 和结论矛盾拒绝。它尚未接入正式宿主或冻结套件，不代表 TP4 实机通过；可用项仍必须查询实际 ProductClient capabilities，不由此授予资格。

### 夜间未来 profile 预检补正（12-04）

当前文本范围窗口继续使用原 r3，未重启。未来工具 r5 修正视觉 chat API 的 logprobs=True/top_logprobs=5，并把 message 正文纳入效果和恢复比较；8K 用例单独使用实际 tokenizer 计数5610的长输入，先核对越过4096阈值再开启故障。相同镜像无设备检查通过，实际 ChatCompletionRequest 接受256-token视觉参数；三份 Native SHA/符号和安装来源仍通过。相关视觉契约2项、分段证据2项、只读审查4项 CPU通过。

新的只读独立审查器逐项比较两rank的实际函数签名/源码SHA、Native符号、完整49清单，缺观测不能保留可用标签。旧 reference_resolved_targets 只作为参照，不冒充新 census。后续队列 night-queue-r3/PID3452188 使用源码ZIP c0ae08102116bcc6d69234659ea1c129a3a893ac585ff749bcf18a0649e8d0dd，原队列只在等待时停止，NPU窗口未受影响。

### 夜间 row3 长输入耗时定位

六个 row2 范围场景已完成，两rank实际QMM读取数分别为长输入7步、256生成256步、双请求8步，独立归档复核无问题。row3长输入enable成功后耗时较长，EngineCore报告广播等待。使用非阻塞py-spy只读取样：两个Worker主线程均在冻结mantissa3.reference_cpu的标量循环，宿主等待HTTP；未发现其他设备任务。不能把该日志定性为collective死锁。保留原件/栈SHA，维持原900秒请求与7000秒窗口预算，不为范围冒烟改冻结数学实现；最终效果和恢复以返回原件为准。

row3长输入最终结果：16:18:19 UTC，vLLM multiproc executor等待Worker回包超时，EngineCore退出；请求HTTP500。此前两rank栈均在标量CPU数学参考循环。宿主报告recovery_required、readiness503，clean拒绝要求服务重启，没有宣称资源清零。窗口16:18:25关闭，非OOM、隔离撤销，全部原件保留。该场景不重试、不放宽超时、不优化冻结数学实现。新窗口range-text-q1796314706148987428继续剩余32个文本场景。

首窗口完整原件归档1115419字节，SHA 4eeea1cf0f2641a8907ae17c68d0ab0afada3d32878b9088294a7d7ad0c52026。本地独立核验102文件SHA；7场景中6个row2观察复核无问题，row3失败保留。审查器对失联rank的null计数明确记UNKNOWN，不补零，也不因此中断其余原件审查；新增回归通过。

row3短输入256-token场景持续生成约0.1–0.2 token/s，最终到达宿主HTTP900秒预算，报TimeoutError。与长输入的Worker单步回包超时分开记录。readiness503、recovery_required；审计拒绝SUITE_PREVIOUS_RUNTIME_NOT_RELEASED，未证明恢复。窗口16:41:59 UTC关闭、非OOM、隔离撤销。原件SHA 7b14d597ce870f6f79e346900ee68dfaf2551c8fffa5ebf48aed6dc890054568，本地核验39文件，失败保留、不重试。队列继续新窗口range-text-q1796316119479577627，剩余31场景。

### 范围第三窗口：短请求恢复与分段prefill边界

row3两个并发提交的4-token请求均有变化，两个rank各512次观察/应用/消费/恢复，failed0；按2请求×4模型步×64真实SwiGLU站点核对。关闭与金丝雀通过。但已发布宿主入口将两个提交串行执行，maximum_in_request_scope=1，此结果不是模型同时处理两请求的证明。row2并发观察也保留相同说明。

18.api_half长输入在第二个prefill分段触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED；冻结product_request.py的后续步条件仍要求单token decode。实际两rank日志与源码位置对应，属于不同于row3耗时的分段prefill执行边界。EngineCore退出，readiness503，恢复未证明，窗口隔离撤销后新窗口继续；不修改冻结逻辑、不提升资格。第三窗口48原件本地SHA复核通过，归档SHA f09a1ac2e5343373605bc29392c769d2af9bc86f8595da0ab5f62141f4f8802a。

### 夜间范围第四窗口（2026-12-04 01:13 北京时间）

18 的256生成与双提交恢复通过；MLP输出长输入复现分段prefill映射拒绝。累计13场景中9项观察复核无问题、4项失败保留原件；不放宽门禁、不修改发布版本。第五窗口重新建实例继续，旧窗口隔离已撤销。详情和SHA见 night-range-window4-review-20261204.json 与 night-range-boundaries-20261204.md；统计由逐项审查生成，不增加资格。

### 夜间范围第五窗口（2026-12-04 01:33 北京时间）

MLP256与双提交观察恢复通过；量化饱和长输入最终由第二段prefill映射守卫拒绝，不能将较早CPU效果统计栈误写成超时。原件86文件复核，累计16场景中11项复核无问题、5项失败，第六窗口正在启动。代码和超时保持已发布版本，资格不变。

### B8 范围观测工具补齐对照（2026-12-04 01:49 北京时间）

提前检查发现双并发fault不能直接与单请求baseline作因果比较。仅工具补入B8双并发的两轮baseline及同样并发的OFF，按提交ordinal比较，乱序不产生假变化，缺项/重复项/请求失败不视为相等；两轮baseline不一致则标为不可归因。4项新CPU和5项相关原件/视觉测试通过，r6工具快照无设备安装导入/Native符号/请求格式通过。注意“同样并发提交”不等于已证明baseline与fault具有相同实际调度批次；本轮只是范围观察，不生成资格或强因果结论。

工具ZIP SHA 005863f72fea70f2dd3f152949bfb31b2933d087644fda32da5493cc51b96ea3。只替换等待队列父进程，保留第六窗口控制器和容器运行；下一窗口起用新工具，已测产品wheel和当前r5工具快照不变。交接原件见night-queue-r4-handover-20261204.json。

### 夜间范围第六窗口（2026-12-04 01:56 北京时间）

量化饱和256生成HTTP900秒超时，C隔离后关闭窗口；未填零计数，未延长预算。累计17场景，11复核无问题、6失败。第七窗口正式使用已CPU/无设备核验的r6观测快照，发布产品未变。

### KV离线审查器（2026-12-04 02:04 北京时间）

新增review_kv_range.py仅在本地读取已封存原件，不进入NPU工具r6快照。用已通过套件T4的真实64调用/64首次消费/144累计区域读取原件校准，并通过5项CPU检查（含缺失计数保留未知、身份漂移和恢复缺件负例）。初稿错误要求两个rank的provider owner相同；根据persistent_product_host实际契约改为每rank独立钉住owner/generation，跨rank核对请求ID、调用序号、站点及slot数量。CPU测试明确覆盖合法的不同rank owner，避免新增误拒。这不是产品修改，也不把T4旧结果计入新的KV范围验收。

### 夜间 row14 长输入实证（12-04 02:12）

第七窗口中间审查：row14_int8_token_post 的3650-token长输入通过独立KV原件审查。16全注意力站点×(4次prefill+3次decode)=各rank112次调用；各rank512区域及首消费者证明、2592次区域读取，全部字节恢复，OFF/health精确、资源归零。输入分段槽位合计3653，结果有变化。证据见night-row14-long-kv-review-20261204.json，session原件SHA bc1201aee362ff17e5159e263789edb96cb7fb4f7f7b019d302869e217c3ff97。该项是扩大范围观察，不新增资格。

核对发布版kit_service.py与b1_service.py：持久Ingress的tokens检查均为整数0<tokens<8192；本轮使用相同检查，未为扩大范围观察修改产品准入。

row14的256-token场景也完成：25-token输入，16站点×256步=各rank4096调用/区域/首消费者证明；累计区域读取526320次。changed=applied=4096、failed=0；原件恢复SHA全部一致，query/clean均exit0，OFF/health精确。单rank快照8079642/8078948字节，低于16MiB阈值但recommended_additional_requests_before_clean=0，按建议本次后clean。整个场景含基线、金丝雀和关闭对照878.688秒，不将它误当成单条故障请求耗时。独立报告night-row14-generation256-kv-review-20261204.json；不新增资格。

row14三场景已完成。双请求各4token：2×4×16=各rank128调用/区域，累计区域读取288次，failed=0；两个输出均有变化、OFF/health精确、清理审计归零。宿主maximum_in_request_scope=1，仍是串行队列，不作为模型并行证据。三份独立KV审查分别为night-row14-long/generation256/concurrent2-kv-review-20261204.json。

第七窗口已关闭：174文件逐SHA复核，归档SHA b5113afd136bea2b797eaa34d6d2b15cb68010a86226f8efb2628b944dd80aa4。量化饱和双提交、row14三场景通过观察复核；alias15长输入在后续prefill触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，引擎退出，不记恢复。row14三份KV报告在本地解包后独立重新计算，与远端报告全部一致（night-row14-local-replay-20261204.json）。新窗口继续alias15其余场景，未重跑失败。累计22场景，15复核无问题、7失败；全为范围观察，无新增资格。

### 只读普查元数据修正（12-04 02:45）
CPU复现PyTorch weight位于_parameters，原inspect.getattr_static会漏报。只改readonly_survey.py：从_modules/_parameters/_buffers获取成员，记录实际对象类型，以及精确Tensor/Parameter的shape/dtype/device元数据；不读张量字节，不调用插件property，不调用任意路径。10项普查/审查CPU加4项49目标语义选点检查通过；无设备独立安装、Native符号和请求参数预检通过。night-tools-r7 ZIP SHA a32c718e6fa390b0e5c9279323a716d681601f029ed671f94fca3de9d9e8a215，18个其他工具文件与r6相同，产品未改。仅替换队列父进程：13745→447597，现役窗口range-text-q1796322606607044842、控制器330786和容器身份不变；新队列等待此窗口完成后继续，当前NPU快照仍为r6。记录见night-queue-r5-handover-20261204.json。

第八窗口：alias15的256生成和双提交效果及恢复复核通过；16站点×256步，各rank4096次调用，changed=applied=consumed=restored，failed=0。row19_bf16_reverse_splitk长输入在后续prefill触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，两rank回传同一守卫，引擎退出，恢复未证明。70文件独立SHA核对，归档SHA 4da6e66048917e13d68d83c42d36ebab22d5e71d7299e0304b6297d8bf9f1d0d；详见night-range-window8-review-20261204.json。下一窗口继续row19其余场景，产品不变。

时钟口径：状态原件窗口时间来自npu-dual，observed_at/updated_at来自本地桌面。实测远端比本地快35.87秒（往返0.99秒），已在state.clock_basis注明；不改原时间、不修改服务器时钟。所有窗口截止使用远端monotonic，不受这个跨机偏差影响。见night-clock-observation-20261204.json。

第九窗口已独立审查：58文件SHA核对，归档 e92865229de41e1c6812d896959854ed1fbf72c626a20277ea6f930b77fd75e0。row19的256生成与双提交均恢复通过、接口无可见变化；双提交每rank8次调用，changed分别0/4，未变化不是失败。22长输入触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，两rank同错，引擎退出；恢复不作通过。独立审查night-range-window9-review-20261204.json。状态统计另列接口效果，防止把“原件复核无问题”误写成“效果必定可见”。

### 夜间采样刺激修正（12-04 03:23）

第十窗口的22在256生成和双提交下效果、恢复复核通过。row24长输入首错为PRODUCT_FINISHED_ID_RESCHEDULED，不能与其他项的PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED混为一谈。核对发现范围工具统一temperature=0，而发布版shared_profile_probe.py的row24使用0.8，产品要求EXTERNAL_SAMPLER_POSITIVE_TEMPERATURE_REQUIRED。因此该长输入记录为“无效采样刺激＋观测路径失败”，不能当作有效的采样效果试验；原件不改、不覆盖。62文件逐SHA复核，归档7ead0ec66bb83a12ee900d57e78b0f10e65d8d2d8a48d6dafb9958ff12c1158b，见night-range-window10-review-20261204.json。

后续第十一窗口仍在STARTING且没有任何range结果时，停止本任务容器及该窗口隔离，保留operator-stop-reason.json。window.json记录19:18:09 UTC关闭、isolation_removed=true；没有注入、不计场景。OWNER_RELEASE_REQUESTED是窗口release标记的通用错误名，本次是Codex避免已知无效刺激主动停窗，负责人没有停止夜间任务（根STOP不存在）。

仅改范围工具range_cases.py：精确名称external.row24_exponential_noise的基线/故障/OFF和注入前金丝雀使用0.8；其他机制参数保持原样，产品不改。9项CPU检查通过。night-tools-r8与r7仅此文件不同，其余18工具文件逐字节相同；ZIP SHA 3be6955d5bdfe31b51fae629365087c787fab3c2095c9f45d0b1c388b661b5eb。无设备验证通过后从新窗口继续剩余场景，不重写或自动重试已记录的长输入失败。当前采样长输入在正确刺激下仍未验证。

工具r8无设备检查于19:23:22 UTC exit0完成，产品安装来源和三Native库验证通过，devices=[]；见night-nodevice-r8-20261204.json。19:23:53 UTC启动queue-r6（PID750726）继续剩余观察；根STOP不存在，旧窗口全部已关闭。


第十二窗口：row24修正为temperature=0.8后，256生成与双提交均完成真实采样、关闭及OFF/health精确恢复。两rank分别各256与8次应用/变化/消费/恢复，failed=0，但两场景接口token/文本/top-5 logprob均未变化，不记效果通过。独立归档59文件，SHA d9cb5ff5a95f166615ec328ce955c7d76a53cc7914ba0f0c33396a32ec64690e，见night-range-window12-review-20261204.json。

同窗row40长输入的故障请求返回HTTP400，原因为概率JSON不能表示nan；宿主将请求异常置为C，readiness503，clean exit5 PRODUCT_RECOVERY_REQUIRED_SERVICE_RESTART，audit另报SUITE_PREVIOUS_RUNTIME_NOT_RELEASED。不是PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，也不是OOM。API仍有控制回包，最后由范围工具终止服务并关闭窗口，不能写成Worker因NaN直接崩溃。当前缺新鲜的故障后rank快照，不能将最后一次enable阶段的零计数解释为“没有写入”，也不能仅据HTTP NaN宣称完整机制消费者/恢复证据通过。

发布版reference-host/clients.py的request()在super上下文异常时跳过后续poll；session status返回control.view缓存，因此本次query里counts.complete=true与0值仅是最后成功快照。此为扩大范围观察发现，今夜不改已发布产品或参考宿主；保留首错和C隔离，下一全新实例继续其他场景。后续候选应把快照新鲜度与HTTP异常结算分开设计，只有取得全部rank恢复证明才能改变C结论。


第十三窗口：row40_in_block 的256-token请求在900.1006秒作用域时长处HTTP超时；未拿到完整响应，不能把它与第十二窗口的NaN序列化错误混为一谈。两rank非阻塞栈分别在after_writer:74与已保留区域字节求和:83，仅作采样线索。C/readiness503，clean exit5要求重启，故障后实际计数未知（回包0值是先前缓存）。窗口非OOM，于20:04:36 UTC关闭、隔离撤销。45文件逐SHA复核，归档 f6443ef4e935e97ca2e6e30e9ecc5599a18b8b917d4e2ccbc9012afd496a138c；见night-range-window13-review-20261204.json。未延长预算、未省略检查，新实例继续双请求。


第十四窗口：row40双提交中index1先进入，HTTP400（NaN概率JSON）后宿主置C；index0尚未进入request scope即被PRODUCT_RECOVERY_REQUIRED_INFERENCE_REFUSED拒绝。不能写成“两条请求都完成故障推理”。最大在途scope=1，clean exit5、readiness503，恢复未证明；20:13:32 UTC关闭且撤销隔离。39文件独立SHA复核，归档44cd2eab17366f261fa5fe3fc916997c9e346b73359e171f26910f12e8fcc793，见night-range-window14-review-20261204.json。下一新实例开始41，row40三个范围场景不自动重试。

## 12-04 04:23：41 长输入观察失败，保持发布版

第15窗口 41.tail_column 的 long_prompt 已完成封存和本地独立复算，39个文件SHA全部匹配，归档SHA256 b83c61a855b0bf9bc98c788c027877913bcfa55aaf790fe2ebcc77353a1287c4。首次模型错误为 PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，vLLM EngineCore随后退出；HTTP控制返回500，无法取得OFF/health恢复证明。两个rank计数仍UNKNOWN，不能用enable时的零计数解释故障请求。Docker OOMKilled=false。窗口隔离已撤销，原件保留；新实例继续未测的256-token及双请求观察，不重试这一失败项，不修改产品或资格。状态文件已记录关闭与新窗口开启。

## 12-04 04:36：文本范围观察完成，切换 B8

第16窗口63个原件SHA通过本地独立复算，归档SHA256 a70f16d0e4e469e6ef6aa24db327ac8e9643e7d6ed37c91a219b4743d59b6060。41的256-token请求每rank16个站点各256步，observed=4096、eligible/applied/changed/consumed/restored=4080、failed=0；首步16次属于PREFILL_DIRECT_KV_NOT_PAGED_DECODE，不是漏注。双提交每rank128次观察、96次注入，两个真实请求各4步，宿主最大同时进入1，不能宣称模型并发。两场景返回接口均发生变化，字节/金丝雀/资源清零、OFF和health对照均通过。文本13代表项×3共39场景已完成；25场景复核无问题、14失败/无效。继续B8→8K→视觉→通信；不改变任何资格或发布字节。

## 12-04 04:50：修复夜间 B8 工具配置，保持产品冻结

第17窗口三个场景均在enable被CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED拒绝，原因是夜间工具借用了只收一份金丝雀的shared-profile bootstrap；Batch要求2–8份不同prompt。三份原件审计均证明两rank leases/owners/bindings/wrappers=0，readiness正常，没有fault请求。双请求场景的收尾还错误地把不存在的fault组与baseline比较，报CONCURRENT_CONTROL_GROUP_MISMATCH；这也属于工具问题，不是产品恢复失败。归档39文件SHA全部匹配，archive=47caf75451be39df207644e53cf06051c5573d67073fbd3af5ed9ee1dde29309。

仅夜间工具增加可信B8配置入口，使用已发布configure_product_profiles和两个实际捕获、跨rank相同的金丝雀，逐条发送；不改Kit、Worker、机制、许可或冻结ZIP。修正版13项CPU、同镜像无设备安装/导入、可信配置模拟、Native三库符号检查通过。工具r10 ZIP SHA=af1e3a5310df01b3d11b5fe434daabb25ca3f6dd0a34fa065a5cfb30223e1691；相对r8仅5个工具文件变化、3个工具文件新增，其他14个相同。r9中间预检不代替r10结果。

原窗口全部保留；队列仅对这个精确窗口且证明从未注入的三条记录标为工具无效，其他失败不自动重跑。04:49切换队列控制器至night-queue-r7，保留正在运行的8K子窗口，结束后再补跑B8。源产品字节和资格不变。8K的ROW6_REVIEWED_A2_8K_DEPLOYMENT_REQUIRED则是明确范围限制（要求8192 batched/1 seq，本轮1024 batched/2 seq），不与B8工具错误混淆。

第18窗口8K三场景均因ROW6_REVIEWED_A2_8K_DEPLOYMENT_REQUIRED在两rank enable拒绝，exit4；无fault请求，审计清零、OFF/health一致。39原件本地重放SHA通过，归档cfdca963069650ef391107ea7dac00e96a6eb29a3c3cd795bf501897a7d17788。它们证明配置边界拒绝行为，不是第6行在扩大配置上可注入的证明。新B8窗口range-b8-q1796330977854205092使用r10工具；未沿用旧工具无效结果。

离线复核补充：范围拒绝单列 STRUCTURED_REFUSAL_NO_INJECTION，必须保留两rank拒绝码、零资源和健康状态；缺rank、码不一致或资源未清拒绝通过。并发enable拒绝不存在fault组，仍严格比较并发OFF与两轮baseline，不虚构空故障结果。两项拒绝证据CPU负例和5项并发审查测试通过；第18窗口原件按此规则复算仍通过。此修改只在本地离线审查器，不修改正在运行的r10快照。进度与状态汇总脚本已落库，可从原件复算。

## 12-04 04:56：B8 工具接线实测打通，长分段范围仍拒绝

第19窗口使用工具r10，在两rank配置2份真实金丝雀并完成serial warmup，enable exit0，未安装验收许可。长prompt实际运行后触发 PRODUCT_BATCH_COMPUTED_TOKEN_MAPPING_CHANGED，EngineCore退出，控制HTTP500，恢复证据缺失；不将它混同此前无效工具尝试，也不把它记为通过。39原件本地SHA重放通过，归档e7d27aef6c6e98b536b5608fc5369a053eaf185d7ff42c5da2445cf97776698c。当前新实例补测B8的256生成与双提交；不修改已发布产品。

## 12-04 05:13：B8 余下场景复核与批调用计数

第20窗口51原件本地重放通过，归档10f91884bb94566b9958d9603c661da1796761e757e065450a9a01188415d9cd。256生成只有一个请求，逐rank observed=77824（304站点×256步），applied=0；排除原因是prefill/mixed或decode batch size one，接口无变化，OFF/health精确恢复。它不是单请求可注入的证明。

双提交max_simultaneous_ingress=2，两次并发baseline一致，两个fault请求都出现接口变化，OFF/health和资源清零通过。按原件frame index及事件SHA核对：5个真实模型帧，只有frame2/3是两请求各1 token的纯decode；每rank去重批调用observed=1520、applied=608、changed=577、restored=608、failed=0。每请求参与计数observed=1216、applied=608、changed=577；汇总两个请求为observed=2432、applied=1216、changed=1154，不能当作独立物理调用数。完整帧证据见night-b8-count-review-20261204.json。当前视觉窗口已开启；不改产品资格或冻结版本。

## 12-04 05:17：视觉技术模板拒绝，继续非依赖阶段

第21窗口configure前九个视觉名称在两rank均被技术身份拒绝；无配置或注入。30原件SHA复核通过，归档a5b0d21c8916d3b36b01ae387e8ac8a19fe4ead23f22f4cfaaa8ee964527107e。environment_review_capture.py在文本模型没有视觉塔时的torch.nn.Conv3d类预期与真实CustomOp不一致；这是新增技术模板未由实际视觉身份闭合的问题。冻结包和登记不改，不绕过门禁。12范围场景记未测/阻塞，不能当作通过或执行失败；晨间提出候选修订建议。队列r7已自动停止，隔离撤销。审查后单独开启有界通信窗口range-communication-q1796332448517971994（05:14），随后按原顺序Qwen只读、V2只读。停止入口仍由同一窗口账本覆盖。

## 12-04 05:24：通信长输入证据及只读准备

第22窗口row38_entry长输入在真实请求触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，两rank均报出；EngineCore退出，控制HTTP500，原件计数未知且恢复未证。41文件本地SHA重放通过，归档70a5d3e7b72b85a6909a95fe06d5abe84577c277896fc0b0325da69666855d38。05:23另开第23窗口，仅继续256生成和双提交，不重试长输入。

只读工具r11只增加runner/MLA的静态标志及已加载源文件SHA；不调用描述器、不读张量值、不注入。8项CPU通过，无设备安装/导入和三库符号检查通过，21其他工具字节不变，产品不变；ZIP SHA 4a9a38b081b20700272b1884f9126a09648304879430e57801a172303acbd7c2，下一只读窗口使用。V2开发计划审查器6项CPU通过：实际模型、runner标志、固定源码、两个rank目标一致才列开发候选；不借用Qwen登记，也不对静态函数相同就开放row24/38；实际单循环仍需产品门禁、EP关闭、消费者及恢复证明。

## 12-04 05:41：范围阶段收尾，开始真实只读普查

第23窗口79原件独立重放通过，归档23b47f2c1940e605d7c9ef604a6df6d2ff4cecc410cfc911d1821656c6d499d6。row38_entry的256生成每rank applied/consumed/restored=33024、failed=0；changed为33024/32768，合法地小于等于applied。实际请求256步，事件33024。双提交每请求4步、516事件，每rank合计1032，changed为1032/1024；两请求均有接口变化，宿主最大同时进入为1，不能称模型级并行。两场景OFF/health、字节恢复及资源清零审查通过。

本阶段60个计划场景中，48个已复核（29个执行复核无问题、3个配置拒绝未注入、16个失败或刺激无效）；视觉12场景因技术模板身份阻塞未测。另有3个旧B8工具无效尝试单独保留，不计覆盖。不改变资格、不修改冻结包。第24窗口实际于2026-12-03T21:39:52.932161+00:00（北京时间05:39:52）启动。qwen-readonly-1796333991046773604使用r11，未安装authority、permit或注入，验证49项静态适用性和实际census，之后V2-Lite。

## 2026-12-04 05:48 Qwen只读复核与V2窗口

Qwen窗口 qwen-readonly-1796333991046773604 已关闭并撤销隔离，26份原件SHA重放通过。49项中40项源码/目标检查通过，9项视觉技术模板需适配，两个rank一致；不授予新资格，不改冻结包。V2-Lite只读窗口 v2-readonly-1796334423871897385 已启动，模型目录只读，不装许可、不注入。阶段和窗口事件写入状态文件。

## 2026-12-04 05:56 V2-Lite只读与开发单循环

只读26份原件独立SHA重放通过：Qwen技术模板对照3项静态函数匹配、37项需适配、9项视觉目标不适用，两个rank一致。3项静态匹配为row24及row38两变体，V2产品路由未适配，不注入。另按实际V2模型/源码/站点复核，18.api_half与22.wrong_row进入开发单循环。39op准备工具漏识别Ascend Linear子类；已核对实际源码继承自LinearBase，工具改为完整类名加源码SHA，不改产品；11项CPU通过，R13无设备检查中。当前R12窗口不受修改影响。

## 2026-12-04 05:59 V2首次开发窗口工具路径误报

窗口v2-development-1796334786424096639在任何用例/permit/enable之前停止，25份原件SHA重放通过。历史installed_wheel_probe硬编码/opt/dcat-rf，与实际/opt/dcat-kit-site不符；不能把错误字符串SHADOWED解释为已经证明源码遮蔽。工具改为复用kit_installed_probe，并在无设备容器调用同一Worker方法，加入错误根目录负例。R13无设备检查通过但没有调用该方法，记录覆盖缺口；R14补此覆盖。产品文件未改，原失败保留，下一窗口三项均需重跑。

## 2026-12-04 06:04 V2语义选点CPU候选

按夜间第4.4项继续适配层候选：三个已审查V2路径映射独立角色，其他机制不由角色相似自动放行。6项CPU通过，实际双rank选点一致；Qwen49项精确对照仍通过。代码仅开发线，不修改R14工具快照或冻结发布。

## 2026-12-04 06:09 V2三项开发单循环完成独立复核

窗口v2-development-1796335260592696219的52份原件已按SHA回放，三份会话归档的segments/records逐条校验。18/22/39op每rank applied为220/108/332，failed均0，字节恢复、金丝雀、审计清零通过。18/22仅logprob变化，39op文本变为!!!!；只记单owner单循环开发证据，不登记或借给V4/MC2。22消费者细项未完整序列化，进程resource_tracker收尾告警另行保留。全49项分为开发复核3、视觉模型不适用9、需适配37；详见night-v2-49-disposition-20261204.json。

## 2026-12-04 视觉适配继续只读定点（R15；事件时间见状态文件）

按夜间4.4项继续分析普查缺口：实际AscendConv3dLayer源码匹配，CustomOp.forward分派到实例_forward_method；不能只换通用forward SHA后放行，因为native分支还有enable_linear选择。R15只在只读普查记录此目标的MRO、绑定方法来源及enable_linear/_enforce_enable，不调用方法、不读取张量值、不安装许可。14项CPU通过，无设备检查中；冻结运行时和技术模板均不改。

## 2026-12-04 状态同步短时中断修复

第四个状态同步进程因单次SSH 45秒超时退出，远端窗口控制器和隔离未受影响。已补齐第28窗口OPEN事件，保留远端实际开始时间；第五个同步进程增加记录错误并重试，失败时明确标记观测过期，不伪造窗口关闭。CPU测试验证超时后保留审查、恢复后补OPEN/CLOSE。任务表分开记录采集状态与review_status，避免已审查结果仍显示待审查。

## 2026-12-04 视觉分派只读补证完成

第28窗口两rank都观测到绑定本对象的AscendConv3dLayer.forward_oot，enable_linear=true但当前选中的OOT源码直接调用F.conv3d链路。只读元数据与源码推断分开记录，未执行视觉前向、不授予资格。拟修正需新候选的显式分派身份规则；不泛化放宽实例包装，不修改P5-B.1，也不加入仅TP启动行为的B.2候选。详见night-vision-template-candidate-plan-20261204.md。

## 2026-12-04 视觉分派函数身份补证候选

R15保留了类名/SHA/绑定self，未保存函数对象与类forward_oot的同一性。R16只补该只读元数据，23个其他工具文件逐字节不变，冻结产品不改。15项CPU覆盖同名不同函数、外部self、包装、源码漂移、缺rank和缺目标；独立审查工具只给元数据结论，不生成准入模板。先无设备，再只读TP2，仍不运行视觉注入。

## 2026-12-04 视觉精确函数身份与V2语义边界完成

第29窗口26份原件SHA回放通过，两rank均证明_forward_method.__self__为目标对象、__func__与已审查的类forward_oot为同一函数，未知包装负例已在CPU覆盖。当前原技术模板仍为40项可直接检查、9项需适配，未生成新准入模板或执行视觉注入。R16单改只读元数据，产品不变。V2实际模型源码与原件SHA核对，MoE/MLA角色和仍缺的实例分支/组语义已整理；不从存在模块推断真实执行。冻结截图12文件、两个发布ZIP再核对通过，演示未启动。

模型选点候选补了未知家族拒绝：即使提供已知角色名，也不借用Qwen目标；7项CPU通过，Qwen49目标一致性保留。只影响未发布候选，不影响本夜R16快照。

## 2026-12-04 V2 MoE实际分支补证准备

已核对现场AscendMoERunner源码b24da9cc…：is_internal_router属性检查gate.weight_fp32；shared_forward_impl可在内部F.linear生产路由分数，不能仅因gate模块存在就向gate.forward接线。R17只读记录属性的源码位置而不执行getter，记录_gate实际关联、weight_fp32元数据、序列并行标志、TP/EP实际组成员和配置；不读张量值或执行collective。13项CPU通过，先无设备预检，之后只读V2窗口。冻结包、资格和产品路由不变。

R17未启动NPU。预检期间发现需要区分缓存属性缺失与getter未读取；R18将后者保留为present=true/value_unread=true，新增CPU负例，14项通过。R17原件保留，不覆盖；最终R18独立无设备后再只读实机，产品不变。

## 2026-12-04 V2分支事实补证与窗口审计

第30窗口26份原件SHA回放通过，实际工具清单与R18 ZIP逐文件一致；窗口关闭且隔离已撤销。两rank的26个MoE父层均is_sequence_parallel=false，存储_gate的weight_fp32均未发现；getter未执行，不能写成真实请求路由已观测。全局_EP对象成员虽为[0,1]，配置EP=false且MoE ep_group未配置，不能用组对象存在推断EP开启。详细事实见night-v2-moe-runtime-review-20261204.json。30个夜间窗口的OPEN/CLOSE和隔离撤销记录完整，当前无活动NPU窗口。模型角色候选8项CPU通过并对照实际双rank census；接口契约草案已补齐。均未发布新产品、未修改冻结包。
