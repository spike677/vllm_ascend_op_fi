# 夜间结果快照（未结束）
本页截至北京时间12月4日05:17；实际运行状态和后续阶段以 releases/yellow-handoff/p5-b1/overnight-state.json 为准。负责人尚未停止夜间工作。以下不把未完成的阶段记为通过。

| 交付/阶段 | 实际状态与证据 |
|---|---|
| P5-B.1 | 已推送；tag blue-q38-a2-v1-p5-b1-20261203-r1；发行115731cc790085eed480838eef9117f517109a3d；ZIP SHA ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c |
| 冻结截图 | demo-freeze-20261203.json SHA bcf9a5be9be505991aa6598b1a5c41bfd092b76f41545e123c3c6eda6992b7f6；12文件after-kit SHA不变，服务未启动；仍需负责人确认并做before-morning-demo复核 |
| 黄区套件 | LATEST.json=READY 已推送；套件ZIP SHA f10dfa70930dcc75e99fb83c4a4088e7f9c721bfdc4514d337fe48f0aa725e02；host_setup→start_service→T0–T7→rollback A2通过；425原件独立复核。蓝区使用模拟dcat，黄区ELF未被冒充验收 |
| B.2候选 | CPU通过，未发布；现有49项在TP4仍逐项不适用，不授予TP4资格。假设表见p5-b2-tp-assumptions-49.md；宿主availability投影仅候选、未接入冻结套件 |
| 模型语义选点 | Qwen49目标CPU对照一致；只读普查工具、Native符号无设备预检通过，尚未完成新一轮Qwen/V2实机普查 |
| 范围冒烟 | 20个已关闭窗口（含1个注入前停止、1个B8工具配置无效）共45个范围场景：27项执行复核无问题、3项配置边界拒绝且健康恢复、15项失败/无效；接口变化22项、无变化5项、未知/未注入18项。文本39场景已走完；另3次B8金丝雀配置错误不计入覆盖。8K三场景为结构化范围拒绝，未注入且OFF/health一致；B8长分段prefill触发PRODUCT_BATCH_COMPUTED_TOKEN_MAPPING_CHANGED，256生成单请求按规则不注入，双请求出现效果并恢复。第21窗口正在视觉profile继续12场景，之后通信3场景；详见night-range-progress-20261204.md及逐窗JSON，不生成新资格 |
| Qwen只读 | 排队，未完成 |
| V2-Lite只读与开发单循环 | 排队；模型目录仅只读核对config，不写入、不移动、不删除；待实际普查后再决定开发单循环的适用项 |
| 架构草案 | v11-architecture-draft-20261204.md，未发布实现 |

范围发现：row3 k=3长prefill受标量CPU参考计算拖慢，Worker超时；256生成超过HTTP900秒。18、MLP、量化饱和、alias15、row19和22长输入在后续prefill触发PRODUCT_ACTIVE_REQUEST_MAPPING_CHANGED。以上均保留首错并隔离服务，不放宽门禁。row2的两个变体三场景均已复核；18的256生成、双提交和row3双提交恢复通过。双提交被宿主串行化，不证明模型级并行。row14三个范围场景均已完成真实KV消费者与区域恢复审查，并用本地归档重新复算一致。当前结果不改变v1正式资格。

05:12新增阻塞：第21视觉窗口九个名称均因技术模板的torch.nn.Conv3d.forward与实际vLLM CustomOp.forward不一致，在configure前被拒；四个代表项的12场景未测。模板来自文本实例的明确非现场视觉预期，不能当作视觉实测。原件已封存，未改冻结登记；详见night-vision-technical-block-20261204.md。第22通信窗口05:14启动，之后继续只读普查。上表视觉“正在继续”是此前状态，以本段和状态文件为准。

套件CANN差别已经写入 overlay-runtime-note.md：P5-B和首次套件都是镜像overlay，差别是B.1新增映射身份准入；同一image原字节只读挂回原路径使maps/stat可核验。产品和Native注入库字节、算法、选点、恢复协议没改；不承诺inode/地址/性能不变。最终套件效果和恢复已实跑。

负责人停止入口：

```sh
sh /home/dcat-overnight-20261203/release-cards.sh
```

此脚本按本夜账本及PID/容器label核对，仅停止本任务窗口、队列、控制器和隔离监控，释放卡2/5，保留原件；不删除模型和证据，不修改Docker派发配置。冻结截图服务今晚未启动。每窗启动前检查/home≥15GiB，单窗有界；后续每个阶段及窗口开关继续写状态文件。
