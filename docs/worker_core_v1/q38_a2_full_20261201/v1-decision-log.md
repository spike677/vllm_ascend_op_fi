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


### B.1-r2 范围固定与业务调整分流（12-04，附件 8d6f3053）

B8 两处接线修复已在源码 8d8a378b81395a0d82e7151fc2a1cfe0f90be634 下冻结；本轮不再修改产品、Native、测量和演练代码。产品候选 implementation SHA 为 0b88960b748d0ff377f24476ac7e816a6fe23f63ab9d61718cbb9d28e6502b69，可选测量 wheel SHA 为 a9b8a5e87ca63dd9bd99f4eed25334d30cdf6f61d522fe518b97d2d083e387df。CPU 817 项，0 失败/错误、2 平台跳过；安装检查 494 文件通过。

同一候选的 B8、8K、通信以及 7/14/18/40 已审查通过，视觉九项继续；最终发布必须等待视觉与独立包检查完成。7/14/18 的原四题测量、hidden 及三阶段演示回答与 r1 原件精确一致。B8 真正调度帧大小 1、8、8、8、7；完整 token 组两 rank 同序一致，八题按 choice index 对齐，四题回答变化，八题恢复精确。通信 16-token 配置的本次短回答不变，只报告实际数值改动及恢复证据。

本次只改文档、报告和新版本清单：39 有限值数值偏差；23 +Inf 现象代理、NLL/PPL 不可定义；7/23/28/35/30 的用例名称和结果标明现象代理。截图使用 manual/ 的标准 JSON curl，不使用自动演练工具的 text/plain；已有实测原件不改写。31 个典型行中剩余 21 行由负责人手动实跑，不恢复自动文本队列。截图服务仍等待负责人确认。

实际宿主入口串行、四参数、max_tokens=1–64、默认 temperature=0/seed=42、<=4 的 min_tokens=4/ignore_eos=True、固定图片和 B8 单 HTTP 八 prompt 都写进使用约束；1–3 冲突不在 r2 修复。历史长输入/分段 prefill 守卫、通信引擎退出、持久快照容量、生成与 list 开销以 boundary-evidence 原件和审查副本说明。

直接业务 API 并发、参数透传、用户图片、零命中原因、能力准入、B9/B10、其他容量、TP/KV 层数及性能分页均进入 v1.1-business-adaptation-plan.md，本轮只给计划。截图全部结束后才在独立实例按 post-screenshot-concurrency-plan.md 验证并发后果；不得在截图服务试验。


### B.1-r2 冻结及交接就绪（12-04）

最终发行提交118b9c01200a50d334a87f016599b9c2d0019c42，源码8d8a378b81395a0d82e7151fc2a1cfe0f90be634，标签blue-q38-a2-v1-p5-b1-20261204-r2。主包SHA256为643cf3cb1ed6cca9e083d33d612ecfcbf6db2383988a4c9b97ec8b0555d2d7c5。五个同包窗口均已关闭、撤销隔离并复审通过，合计16个变体用例；典型清单10行有当前原件，21行待负责人手动实跑。最终ZIP无设备实际安装通过，887文件SHA、404个shell语法块、旧重复CFE的解析/合并和回滚通过；模拟器证据不冒充现场ELF。

新的交接目录p5-b1-r2及LATEST状态READY。50个新截图文件冻结，原r1的12个文件未变；当前未启动截图服务。黄区从本版host_setup.sh重新开始，重点检查T1/T2。标准JSON手动命令、代理/数值口径、使用约束、v1.1计划随包提供；截图后独立并发测试仍等待全部截图完成。

### B.2 风险退路和工具补跑（12-04 夜间）

按照附件26da3ed3，在持久类Worker迁移完成两次实机修复后，第三个窗口仍失败，已通知负责人并执行约定退路：2/12/14/21/40继续走宿主入口，其他能力直连vLLM。停止本轮Worker迁移，不做第三次迁移修复。候选源码e91dd95e，implementation SHA 742863701fef340f0219ce272bc5c4507a05928c604f689810ce127cf13252f2；完整CPU 922项、2项平台跳过，无设备安装511文件核对通过。以上不是B.2发布通过。

回退后的工具补跑分别暴露：trace观测器跨越dcat select；测试启动只在Worker导入页通知插件、EngineCore未加载；HTTP health空body被错误解析为JSON。均保留原件并修工具，产品wheel身份不变。页通知复用已安装kv_engine.register，通过测试包general plugin声明加载，未改第三方源码。主动失败窗口的rank1真实消费者、双rank B类恢复、受影响请求ID、字节/资源证明和OFF/health完整hidden/logits已独立复核；31请求和三循环仍须补完，不将局部证明登记为整项通过。逐窗口SHA、隔离撤销状态见overnight-state-20261204.json。

49项历史输入已逐项重验原件及完整release chain，均通过输入检查；它们只作为源证据对照，不是本候选通过结果。段5按实际登记profile部署参数运行，不用段4的8192大配置替代1024登记环境。工具将MEASUREMENT_RECOVERY_V2写入当前scope和cycle，日常clean不伪造canary_exact；登记继续用安装包现有measured_registration门禁复核独立恢复测量。


### 2026-12-05 B.2 工具许可修正与登记预检

- row14 宿主退路窗口已独立复审通过，原件 SHA256 `56b03ee8ff882efd0295411e7765f82b6c89287a78e52c64f2435f4664aa67d5`。证明包括仅 rank1 主动失败、两 rank 动态归 B、31 请求及后续三循环、完整 hidden/logits 恢复、审计归零；不授予登记资格。
- 共享文本首轮在装许可前被测试脚本误用的持久类辅助入口拒绝：`_v2_example_mechanism` 不存在。故障未开启，A 类工具错误；原件 SHA256 `3461f624529b73810cd907f9276571219752829ab4b69ef138139ec300108781`。测试 authority 改为调用现有 `install_deployment_acceptance_permit`，只允许已配置且已选择的明确机制；普通、持久与错误名称 CPU 检查通过。产品文件和 wheel 未改。
- 五种登记 profile 的打包及独立无设备导入预检通过。B8 沿用 8 个实际引擎请求和三轮基线；8K 仅复用已核对原件中的题目，不复用结果；视觉随工具打包确定性图片；通信预加载固定 SHA 的已有 Native 库。完整记录在 `b2-registration-profile-preflight-20261205.json`。五种实机共享路径未全通过前不得启动登记。


### 2026-12-05 B.2 段4进展和登记工具冻结准备

文本18/26fia/41、B8、8K第6行、视觉17与外部Conv3d已在同一候选上独立复审通过，原件SHA和关闭隔离证明见 overnight-state-20261204.json。通信窗口正在运行；段5仍等待其审查通过。

无设备预检发现scope恢复协议在enable前读取了客户端默认值。仅修工具，在enable/disable返回后记录实际协商协议；不改产品和wheel。49项工具CPU测试、11项完整release-chain测试通过，其中新增测试证明MEASURED新循环可核对旧验收原件，原件字节保持不变。9个登记窗口（49项、5种profile）已重新打包并通过隔离导入预检。历史结果只用于精确对照，新候选实机结果仍为0项，不作提前登记。

段4五种profile全部通过，完整聚合证明见b2-stage4-review-20261205.json。通信原件SHA fd3b48c435da7b8aab65b4408979d213a270e44d39e20f2b4c87fcdfc92045a4；Windows长路径解压失败按A类工具问题处理，短目录复取校验通过，不重跑实机。段5持久权重4项窗口r4-registration-1796402024239629167已启动，登记尚未通过。

段5第一组4项（row12、row21、row2两个变体）已通过FINAL_RELEASE_CHAIN_VERIFIED：本次新循环与原验收目标/行为指纹、环境和恢复证据核对通过。原件归档SHA 3b13a6b921bb127760b0b8b8be588d95f823a71d2b7f56057260a05cde89ea8f；尚未生成L3，不提前授予资格。10个KV变体窗口r4-registration-1796402748194925104已启动。轮询工具适配登记run.json无row字段的结构，不改已运行包和产品。

KV组首项在disable和detach均完成后，证据工具懒加载experiments.blue_rows14_40_38_20261201.review_kv失败，属于A类工具打包缺件。原件SHA add07aa0e29a5123bf487eee114d4f6034141e304e885a0df12bee8cc3ca2d62；两个rank的真实读者、区域与非目标字节恢复已离线复核，缺后续OFF/health，不能通过。新包保留原review_kv源码并补依赖，不改任何wheel；新增隔离预检实际调用row_evidence的拒绝分支，旧包复现ModuleNotFoundError、新包通过。仅KV组重跑，4项已验证证据链保留。

## 2026-12-05 row40 registration observation correction

KV window closed and isolation removed. Eight row14 final chains independently verified; retained without rerun. row40_cross_block failed NONFINITE_COUNTS_REQUIRED because the fixture routed to the hash-only product canary trace. Reuse the existing row38 observation trace in the validation package only (counts plus first observed nonfinite module); no wheel, mechanism, Native, or qualification change. CPU route/NaN/cleanup/authority and partial-review tests: 8 passed. Installed-only package preflight passed. Rerun only the two row40 variants. Originals archive SHA256: 94c23a23f985a6d38252d6dcbc8b07d725b32e2b65857f952bfc20e856b22599.

## 2026-12-05 10:54 resume checkpoint

Owner requested continuation. The local queue process was absent; remote row40 cross/in-block finished successfully at 01:32 CST and removed isolation. Later windows had not launched. Resume from original SHA verification and independent row40 review, then Native in the approved order. No completed chain is rerun. The 08:30 report was missed; do not represent the idle interval as active validation. Product remains e91dd95e / 74286370.

## 2026-12-05 Worker 迁移根因与回切

按负责人暂停登记后，CPU 对比确认 023cc5a3 第三次窗口和23:33窗口均漏 EngineCore 页通知插件。使用原产品 wheel、只补工具包复测通过。完整记录见 b2-worker-migration-root-cause-20261205.json、b2-worker-trial-review-20261205.json。第一条许可移除成功且最终审计归零；finally重复移除被拒保留为 A 类工具收尾记录，不抹除。撤回退路7处产品改动，保留已修正并发提示；重新固定身份、完整CPU与安装检查后，按14+35顺序跑新身份。旧15项不重标。服务器队列试验于12:21关闭并自动暂停，隔离已撤销。


## 2026-12-05 B.2 新身份逐窗复核与正式模板

持久权重首窗四项已通过完整证据链门禁，原件归档 SHA 23c094177af32fc39a3de354efb865aac216d2d51700f166f44da9310927a9e2。服务器采集与 Codex 独立复核分别记数。后续无许可准入固定使用 r3 的技术模板（包含 r2 真实视觉 forward_oot 修正），SHA d62acabd6fdab6557db5b298b55b9145ab217f102bbc16a3bff0bc8bb471d289；12 月 3 日旧模板不用于本次正式准入。当前产品源码0495e808不变；正式准入工具将五种profile的大配置设置为8192/8192，49项资格仍由各自原profile证据生成，不扩大范围。


## 2026-12-05 新身份持久类14项完成

权重4、row14八个KV变体、row40两个变体全部通过完整证据链复核。按计划继续新身份原生HCCL，再Native三项；旧身份结果保留而不计入当前数。产品源码0495e808不变，正式资格仍等待49项完成后生成。打包资源从r4固定提交校验读取；技术模板与r3的已修正视觉内容完全相同，行7/18/30沿用r4已更正映射。

## 2026-12-05 新身份18项闭环

原生HCCL及Native20、26fia、41均通过完整证据链，累计18/49；服务器按计划进入B8。正式无许可窗口另做安装预检，必须移除验收fixture、保留产品general plugin并固定新L3 SHA；预检不生成资格。冻结产品、当前运行执行器和已完成原件保持不变。

## 2026-12-05：单入口新身份49项复核完成

候选0495e808的49项已采集并由原完整证据链门禁逐项复核通过。十个窗口的原件归档和SHA保留，隔离均已撤销。旧退路结果不迁写。继续生成L3/正式登记/CFE，随后安装包公共扩展、无临时许可、五profile大配置检查；未完成此检查及最终ZIP安装复审前不发行。LATEST和截图服务仍等待负责人确认。


## 2026-12-05 B.2 configure 最小修复与合并窗口

49 项在来源源码 `0495e808` 下完成新单循环、独立复核及 L3。正式 36 项文本启动的 configure 超过 120 秒；同字节 wheel 的只读诊断证实双 rank 在 130.985 秒完成，随后测试工具 list 的 300 秒期限到期。诊断未注入，窗口关闭并撤销隔离，原件 SHA `c3812c29db859f770a6a6559dfd2eba3d30add8053e2dba7f3f1f27b529b327b`。

负责人 17:32 补充已采纳：只改 `dcatpfi_tools/serving_start.py` 的 configure 等待期限为 600 秒，其他 RPC 仍为 120 秒；Worker、机制及 Native 字节不变。新候选源码 `fe78f707`，完整 CPU 执行 923 项（921 通过、2 项既有平台跳过）、无设备安装 510 文件核对通过。

等价验证与免许可检查合为五种 profile 的同一批窗口，不启动已准备的独立代表项窗口。六个代表项覆盖普通文本、持久文本、B8、8K、视觉和通信；固定原 0495 原件的题目、采样、两 rank 完整 logits/hidden 哈希，正式 dcat inject/query/clean，业务直连 vLLM。观测扩展只读且使用正式部署鉴权，不安装验收许可或测试 authority。源 49 项 L3 不改身份；候选迁移文件仅供这批检查，五窗口通过和 ZIP 独立核验以前不得发行。

启动等待预算放宽仅限工具，窗口仍为 6900 秒（小于三小时），单锁占用卡 2/5，启动前 /home 至少 10 GiB，关闭后撤销隔离。固定队列只执行、存档、检查 SHA 和审计，不诊断、不重试。每 profile 记录 vLLM 就绪、configure、能力查询和 list 耗时。

本地新增工具测试 4 项通过。曾尝试整个 installed_serving 模块时，本机 Windows 缺 c10.dll 依赖导致一项环境加载失败；这不是候选完整 CPU 门禁结果，完整 923 项记录保留不改。

冻结后仅推送新标签、截图冻结清单和单入口逐行手册；不切换 LATEST、不启动截图服务。


## 2026-12-05 负责人追加能力缓存

按附件 308d47df：宿主静态能力缓存与 configure 超时合并进入 B.2，保留 0495 的完整源 L3，五种 profile 合并验证；Worker 重复身份读取不改。实现、身份失效边界及中止旧候选原件见 b2-capability-cache-review-20261205.md。原 49 项登记耗时与启动失败／诊断／范围调整分开记录，不能把未注入窗口算入正式验证。


## 2026-12-05 owner revision e1d5a92a: text-only host migration

Keep all49 source0495 registration records. Only one public-extension, no-permit text service (36 entries): list twice, show, 18.api_half and row14 token-post inject/request/clean, compare full logits and hidden hashes against the source49 originals. No additional NPU profile windows. B8/8K/vision/communication formal startup is deferred to screenshot execution and must be reported as untested in this candidate. Keep ZIP independent verification and LATEST unchanged. A text-window failure stops for owner report without expanding scope. Full CPU934 and tool CPU38 passed. An initial no-device archive was incomplete because Python could not read wheel ACLs; preserved failed record, rebuilt the byte copy via PowerShell and rechecking.


## 2026-12-05 4454cc6a and owner approval: observer order and scheduler refusal

Text window stopped after row14 raw observer remained installed: all ranks refused select before provider enable. Baseline32positions/rank matched source49 logits and hidden. Configure130.603s, list1.065/1.065s. Archived SHA1fdcd903d72e8c15e32b9729b4e2161f17d8975b2fbf20a5409cb5d7af693c62. No final audit was emitted; owned container stopped, controllers ended, index absent, isolation removed. A tool-order defect and independently reproduced C scheduler exception defect are distinct. Owner approved host-only scheduler/display repair; Worker/mechanisms/Native remain unchanged and49 L3 retained. New text window uses packaged dcatpfi-effect and duplicate-row14 inject followed immediately by direct HTTP. CPU refusal/timeout/single-rank tests reproduce pause leak before fix, pass after fix. Unknown rank/foreign pause stays isolated. LATEST unchanged.


## 2026-12-05 B.2 宿主调度修复与同范围验收

负责人批准仅宿主修复：只恢复本宿主取得且全rank无写入或已恢复的暂停；不恢复其他控制器暂停，未知状态保持隔离并给出clean/重启步骤。安全前置拒绝显示“未改动状态，服务可继续”。六个宿主文件变化，Worker/机制/Native不变。源码55174b6f，CPU938通过/2既有跳过、工具41通过、无设备511文件核验通过。A2同文本窗口36项入口及18/row14逐位对照通过；row14重复inject拒绝后直接业务请求完成。完整窗口18分33秒，隔离已撤销。

源0495的49项L3与技术模板不变，经显式宿主审查迁移。其余profile不另开验证窗口，留到截图。仅收尾工具将Path参数写入JSON时出现序列化错误，修正工具并重新生成门禁文件；未改产品或重跑NPU。最终门禁以b2-final-candidate-gates-20261205.json及其中v2迁移完成记录为准。LATEST不切换、不启动截图服务，完成ZIP独立核验后再发布。
