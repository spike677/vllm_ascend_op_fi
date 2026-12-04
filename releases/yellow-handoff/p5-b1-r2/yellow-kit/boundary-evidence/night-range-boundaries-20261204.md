# P5-B.1 范围观察发现（持续更新，不改变资格）

实测组合：A2 卡2/5、固定0.26镜像、CANN9.1、Qwen3.8 W8A8 TP2、eager，服务max_model_len=8192、分段prefill预算1024。运行的是已发布B.1 wheel与参考宿主，不是B.2候选。所有观察不生成新登记。

| 代表项/场景 | 已观察结果 | 定性与边界 |
|---|---|---|
| row2 重量化、参数扰动：3650-token输入、256生成、双提交 | 6场景效果变化，恢复及原件复核通过 | 持久写入各1次，实际QMM读分别7/256/8步，两rank一致；不按读取次数冒充写入次数 |
| row3 k=3：3650-token输入 | 首prefill未完成，Worker回包超时，引擎退出 | 两rank取样都在标量CPU参考；不是已证实的HCCL死锁；非OOM |
| row3 k=3：短输入256生成 | 持续生成约0.1–0.2 token/s，HTTP900秒超时 | 与首步Worker超时分别记录；恢复未证明，readiness503 |
| row3 k=3：双短请求各4token | 两条有变化、恢复通过；各rank512次消费/恢复 | 2请求×4步×64实际站点；宿主入口串行化，不是模型级并行 |
| 18.api_half：3650-token输入 | 第二个prefill分段触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED | product_request.py后续步仍要求num_scheduled_tokens={rid:1}等decode条件；与允许分段prefill的扩大范围不一致；引擎退出 |

错误场景都保持首个错误、readiness503/recovery_required，不能宣称资源已恢复。结束窗口撤销隔离，保留原件；之后使用全新实例继续其他场景。未重复失败场景，未增加超时，未改冻结守卫或数学实现。

四份独立窗口审查见 night-range-window1/2/3/4-review-20261204.json。并发字段必须同时看maximum_in_request_scope：row2/row3均为1，因此这里只证明同时提交后排队执行的行为。B8的真实并行观察尚待执行。

后续候选方向仅作记录：row3若要支持更大范围，应评估保持全BF16位模式等价的参考计算优化，不能删除逐元素校验；公共请求映射若要支持多段prefill，需要对真实调度阶段、输入行归属和恢复边界重新验证，不能只删除守卫。今晚不据此修改已发布版本，也不把建议当作修复完成。

第四窗口补充：18.api_half 的256-token与双请求场景均完成效果、计数、恢复和资源清零复核。256步各rank共41216次调用，changed=41199，failed=0；少于applied的17次是未发生数值变化。双请求仍被宿主串行化。external.mlp_output_rows 的长输入也触发 PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED（同一后续prefill守卫），引擎退出，恢复未证明；原件日志SHA e937935ce1d20e313326c0509d5ba3b5d3fb205f6f9c9178ee34deef127cfd8b。第四窗口123文件全部SHA复核，归档SHA d4f7238781897e7c1d2e3279f74aaf6c0a000fafc8bad6a228bf9a87f4bd92ae。

## KV 原件的后续审查口径

row14/row40 的 query.events 是按真实 writer 调用记录的 call_events；region_events 是租约区域，不等于调用次数。reader_observations 是区域读取次数，readers 保存首个真实消费证明，不能把任一字段直接当成模型步骤数。审查时按 request_id＋site 汇总调用，结合 slot_mapping、实际分段prefill和decode步数核对；再逐区域检查消费、request释放前字节恢复、租约归零和双rank请求关联。row40 的不适用首步可以 observed=1、eligible/applied=0，不计作已注入；没有原件证明的步数保持未知。此段仅规定审查方法，不是尚未运行的KV范围通过结论。

第五窗口补充：MLP输出的256生成与双提交复核通过，256步×64站点=各rank16384次应用/消费/恢复。量化结果饱和项的长输入最终在第二prefill段触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED；首段等待时的两个非阻塞栈在numeric_change CPU效果统计，仅记录耗时采样，不能把它写成最终超时原因。86文件独立SHA核对，归档SHA dd15955a55700f1dda25a47e5cdfe9ba32b09c86101eb6c299883eda74556280，见night-range-window5-review-20261204.json。

第六窗口：量化结果饱和256生成在HTTP900秒预算处超时（请求作用域实测900.017977535秒）。采样在fingerprint调用，不把采样当作完整性能剖析。两rank计数UNKNOWN，readiness503、C/recovery_required；clean返回4要求重启，资源未证明清零。关闭旧实例后第七窗口继续。归档SHA 06251c90de82901d6d05074b166b185941a5fd294387af55b807340b4934ab52，独立审查见night-range-window6-review-20261204.json。

原始query中的PRODUCT_REGISTERED/product_qualified=true照实保留：这是已登记入口的状态，不作为本轮扩大请求范围的新增资格。范围工具和独立报告均为qualification_granted=false；long prompt、256生成、双提交的结果不得反写为正式登记通过。

第七窗口中间审查：row14_int8_token_post 的3650-token长输入通过独立KV原件审查。16全注意力站点×(4次prefill+3次decode)=各rank112次调用；各rank512区域及首消费者证明、2592次区域读取，全部字节恢复，OFF/health精确、资源归零。输入分段槽位合计3653，结果有变化。证据见night-row14-long-kv-review-20261204.json，session原件SHA bc1201aee362ff17e5159e263789edb96cb7fb4f7f7b019d302869e217c3ff97。该项是扩大范围观察，不新增资格。

row14长输入补齐HTTP到Worker关联：实际安装的completion/serving.py先加单prompt索引-0，input_processor.py再加8字符随机后缀；两文件SHA和源码片段见night-request-id-source-proof-20261204.json。HTTP cmpl-9b2eca45a2965dbb与两个rank的cmpl-9b2eca45a2965dbb-0-bf5310ce精确关联，见night-row14-long-http-join-20261204.json。仅适用于此单prompt、n=1和已固定源码，不按宽松字符串归一化推断任意请求。

row14的256-token场景也完成：25-token输入，16站点×256步=各rank4096调用/区域/首消费者证明；累计区域读取526320次。changed=applied=4096、failed=0；原件恢复SHA全部一致，query/clean均exit0，OFF/health精确。单rank快照8079642/8078948字节，低于16MiB阈值但recommended_additional_requests_before_clean=0，按建议本次后clean。整个场景含基线、金丝雀和关闭对照878.688秒，不将它误当成单条故障请求耗时。独立报告night-row14-generation256-kv-review-20261204.json；不新增资格。

row14三场景已完成。双请求各4token：2×4×16=各rank128调用/区域，累计区域读取288次，failed=0；两个输出均有变化、OFF/health精确、清理审计归零。宿主maximum_in_request_scope=1，仍是串行队列，不作为模型并行证据。三份独立KV审查分别为night-row14-long/generation256/concurrent2-kv-review-20261204.json。

第七窗口已关闭：174文件逐SHA复核，归档SHA b5113afd136bea2b797eaa34d6d2b15cb68010a86226f8efb2628b944dd80aa4。量化饱和双提交、row14三场景通过观察复核；alias15长输入在后续prefill触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，引擎退出，不记恢复。row14三份KV报告在本地解包后独立重新计算，与远端报告全部一致（night-row14-local-replay-20261204.json）。新窗口继续alias15其余场景，未重跑失败。累计22场景，15复核无问题、7失败；全为范围观察，无新增资格。

第八窗口：alias15的256生成和双提交效果及恢复复核通过；16站点×256步，各rank4096次调用，changed=applied=consumed=restored，failed=0。row19_bf16_reverse_splitk长输入在后续prefill触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，两rank回传同一守卫，引擎退出，恢复未证明。70文件独立SHA核对，归档SHA 4da6e66048917e13d68d83c42d36ebab22d5e71d7299e0304b6297d8bf9f1d0d；详见night-range-window8-review-20261204.json。下一窗口继续row19其余场景，产品不变。

第九窗口中间观察：row19_bf16_reverse_splitk的256生成完成，实际仅lm_head一个站点，每rank256调用；rank0 changed=99、rank1 changed=87，消费/恢复各256，failed=0。本次256个位置的返回token/文本/top-5 logprob均与基线相同；只证明内部机制命中，不声称接口效果通过，也不推断未采集的全词表logits是否相同。双提交继续观察。

第九窗口已独立审查：58文件SHA核对，归档 e92865229de41e1c6812d896959854ed1fbf72c626a20277ea6f930b77fd75e0。row19的256生成与双提交均恢复通过、接口无可见变化；双提交每rank8次调用，changed分别0/4，未变化不是失败。22长输入触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED，两rank同错，引擎退出；恢复不作通过。独立审查night-range-window9-review-20261204.json。状态统计另列接口效果，防止把“原件复核无问题”误写成“效果必定可见”。

第十窗口：22的256生成、双提交均有接口变化且恢复通过。采样row24长输入记录为无效刺激：旧工具temperature=0，而发布用例和采样契约要求正温度（0.8）。它的首次运行错误是PRODUCT_FINISHED_ID_RESCHEDULED，不与其他长prefill映射失败合并。只修观测工具参数，原件保留；正确温度下的长输入尚未验证。第十一窗口在注入前停止，28文件归档SHA 7413e6d5959293bbfdb54def034523fd7f4e8f585c5b8f63564ea5f726a464b3，0场景，不记效果/恢复通过。修正工具通过CPU9项和无设备安装/Native预检后，从新窗口继续剩余场景。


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

## 12-04 04:56：B8 工具接线实测打通，长分段范围仍拒绝

第19窗口使用工具r10，在两rank配置2份真实金丝雀并完成serial warmup，enable exit0，未安装验收许可。长prompt实际运行后触发 PRODUCT_BATCH_COMPUTED_TOKEN_MAPPING_CHANGED，EngineCore退出，控制HTTP500，恢复证据缺失；不将它混同此前无效工具尝试，也不把它记为通过。39原件本地SHA重放通过，归档e7d27aef6c6e98b536b5608fc5369a053eaf185d7ff42c5da2445cf97776698c。当前新实例补测B8的256生成与双提交；不修改已发布产品。
