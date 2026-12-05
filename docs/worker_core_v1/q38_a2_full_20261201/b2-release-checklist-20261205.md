# B.2 发布核对单（宿主缓存候选）

产品源码6d141175802d16e23efe0ada2ac05cddaefeffbc，implementation SHA256 22929061f1ea7520595ece0fe2708c09bc5ac84ba700db86a4f97b6eb9452dae；runtime SHA256 2c29357208260599787e375f0476f596d14ef4eb865ff27dbde3b9029a8d3519。

| 门禁 | 当前依据 |
|---|---|
| 完整CPU | 934项：932通过、2项既有跳过、无失败；cpu-1796464362775006800.json |
| 工具CPU | 38项通过；cpu-1796464468814896700.json |
| 无设备安装 | 511文件核对通过，宿主不导入Torch；install-capability-cache-v2.json |
| 宿主变更 | 四个宿主文件；机制、Worker及Native逐字节不变；b2-cache-shared-byte-comparison-20261205.json |
| 49项登记 | 源源码0495全部完成；L3原身份和记录不改，通过显式迁移进入当前宿主 |
| 文本正式窗口 | 当前运行中：36项、免许可、公共扩展；18.api_half/row14各一次注入、请求、clean并逐位比对 |
| 其余四个profile | 本版正式启动留到截图时验证，不单独开启验证窗口 |
| ZIP独立核验、冻结 | 等文本窗口结果，不提前标记通过 |

业务请求统一直连vLLM。日常inject/clean不自动发恢复校验请求，clean仍要求排空、字节恢复和资源归零。持久类Worker到宿主的临时快照仍随请求增长，保留阈值提示及独立clean。资格登记仍需完整logits/hidden恢复证据。

冻结按e1d5a92a精简要求：全量CPU、无设备安装、宿主字节证明、一个文本正式窗口和两项逐位一致、源49项L3完整、ZIP独立核验全部满足后才发布。文本失败停止并回报，不自动扩大验证范围。黄区LATEST不切换，截图服务不启动。旧标签、ZIP和原件不覆盖。
