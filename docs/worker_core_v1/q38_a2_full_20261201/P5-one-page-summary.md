# A2 + vLLM 0.26 v1：P5 一页交付摘要

最终状态：**48项正式通过，0项E0，0项不适用，1项v1关闭**。范围为49个机制/变体/profile，不是49行故障库；41行台账中，31行映射本次范围，另外10行不在本次v1验收内。库行15、27都映射到同一个关闭变体alias15，因此有29行取得本次正式映射资格，关闭变体仍只计1项。

| profile | FORMAL_PASS | V1_CLOSED |
|---|---:|---:|
| text_1024_batch8_tokens4 | 1 | 0 |
| text_1024_tokens16 | 2 | 0 |
| text_1024_tokens4 | 35 | 1 |
| text_8192_tokens4 | 1 | 0 |
| vision_deterministic_64_tokens4 | 9 | 0 |

源码提交：`1dcadf472e1dc7b8424eda7f8a16aa008c9b3a0d`。原候选发行提交：`a7541815bd2a81572a0dec8d9faafabda8a27479`。最终发行标签：`blue-q38-a2-v1-rf-p5-20261202`；标签所指提交为P5发行提交，不更改原R6标签。实现SHA：`2c4d0c83720e37a4cef7413f8558185289685c7eda871a12fe95edaa7ec36755`。

安装包包含三个原样wheel（0.4.0rc7 / 0.3.0rc7）、680文件完整身份源码、候选源码包、三Native库及构建回执/sidecar、CPU与安装检查、环境身份、L3、41行台账、49项目标census、效果表、两份cfe、安装/恢复说明和决策日志。逐文件SHA见manifest.json、SHA256SUMS。两个大型原件ZIP只在D盘保存，Git交付索引记录路径与SHA；按verify_delivery.py说明合并至registration/originals即可完整离线重审。

验证：原验收均为两个owner、同组Worker三个循环A/B/B；最终42次实际新进程复核加6项同RF同类别/部署代表复用。logits、hidden及命中指纹精确比较，不用容差。CPU 677通过、2项既有研究入口理由跳过；每个实机窗口安装核对477个源码文件。区域恢复、资源清零、OFF/health、金丝雀和负例由完整原件证明。

dcat：RF wheel下公共、外部、持久及B8四类用户路径和重复操作负例已通过。实测是Python兼容入口和PRODUCT_ACCEPTANCE_ONLY真实许可路径，不声称黄区C++ ELF或免许可用户路径已实测；正式CFE由已核验L3生成，Worker可信准入仍须部署接入。

已知限制：

- 只覆盖Ascend910B4、CANN9.1、vLLM0.26、Qwen3.8 W8A8、TP2/eager及登记中的模型/软件/部署SHA；不得借用于A3、V4或其他profile。
- alias15原机制字节未变，但原base内容在不同循环/进程不可重复；保留真实命中和恢复证据，确定性组合关闭，未导出正式能力。
- 28为fresh-prefill query partition效果代理；41只在合法paged decode触发；视觉仅真实视觉编码prefill。无真实调用不制造调用。
- row24证明采样噪声与消费分数变化，模型logits/短文本未变；采样分数不是模型概率。4或16token截断回答不作准确率评级。非有限logits项的NLL/PPL等不可用指标保留null及原因，不设E1–E4。
- row2 B、row14 A/B和单rank失败恢复已实测，持久及普通宿主C隔离已实测；18/Native20模型A/B及未证明同步的通信异常保留原异常、按C处理，可能引擎退出。C拒绝新请求和enable，需重建服务。
- 耗时只记录，不作门禁或优化结论。changed小于applied合法，不豁免eligible失败。

关键决定：不重跑已收尾通过项；仅受影响项修复，最后做RF等价链；不放宽精确门禁；alias重复同因关闭继续收口；同类别复用仍要求精确部署SHA；原件不覆盖，P5只组装验证过的R6产品字节。
