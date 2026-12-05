# B.2 发布核对单（宿主调度修复候选）

产品源码55174b6fef3b249cad08e337ae8659b073844302，implementation SHA256 3159b87bb68f19bc3f92406465cca1649f474991bb9ec0f386a106cb447a6e05；runtime SHA256 78fb0a9599fca150cd4662b3faf0983416e1b8ca745b1d3dc92486587ec103ba。

| 门禁 | 当前依据 |
|---|---|
| 完整CPU | 940项：938通过、2项既有跳过、无失败；cpu-1796466134135484500.json |
| 工具CPU | 41项通过；cpu-1796466354181556400.json |
| 无设备安装 | 511文件核对通过，宿主不导入Torch；install-scheduler-fix-v2.json |
| 宿主变更 | 六个宿主文件；机制、Worker及Native逐字节不变；b2-scheduler-shared-byte-comparison-20261205.json |
| 49项登记 | 源源码0495全部完成；L3原身份和记录不改，通过显式迁移进入当前宿主 |
| 文本正式窗口 | 已独立复核通过：36项、免许可、公共扩展；18.api_half/row14各一次注入、请求、clean并逐位比对 |
| 其余四个profile | 本版正式启动留到截图时验证，不单独开启验证窗口 |
| ZIP独立核验、冻结 | 文本已通过，正在执行最终ZIP独立核验 |

业务请求统一直连vLLM。日常inject/clean不自动发恢复校验请求，clean仍要求排空、字节恢复和资源归零。持久类Worker到宿主的临时快照仍随请求增长，保留阈值提示及独立clean。资格登记仍需完整logits/hidden恢复证据。

冻结按e1d5a92a精简要求：全量CPU、无设备安装、宿主字节证明、一个文本正式窗口和两项逐位一致、源49项L3完整、ZIP独立核验全部满足后才发布。文本失败停止并回报，不自动扩大验证范围。黄区LATEST不切换，截图服务不启动。旧标签、ZIP和原件不覆盖。


最终文本窗口：2026-12-05 北京时间18:31:21–18:49:54，共 1113.36 秒；36项入口均通过。18.api_half和row14均由安装包dcatpfi-effect完成原四题零容差对照，baseline/fault/off/health的完整logits与hidden逐位一致，双rank审计归零。row14重复inject exit 4 后业务请求正常完成，scheduler_paused=false。原件归档SHA256：0f809224cfb018a45804393757913072f78a2639a9661c37e7b652a869522978。

本轮耗时：vLLM启动192.10秒，宿主启动至就绪270.41秒（其中configure 128.33秒），两次list各约1.07秒；row14 inject/clean为141.80/27.74秒，18为103.34/21.43秒。inject仍执行实时准入，本次未减少这些检查。
