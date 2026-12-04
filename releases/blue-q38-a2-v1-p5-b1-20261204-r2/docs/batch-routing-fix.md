# B8 产品接线修复与复测

原件：`r2-batch-1796366763538484326`，归档 SHA256 `b6b19b0dbcab66ee29ff2da861e76b7281f142de64a45fc6826e59d6d649efdb`。两个 rank 均在 attach 返回 `CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED`，exit 4，故障未开启。基线八条回答存在，但不能作为故障批次证据。原件保留。

负责人明确要求修复后再闭环 B8。此次仅修改两处产品文件：

- `dcatpfi_tools/serving_start.py`：B8 使用内部固定元组表示八条金丝雀，捕获完整真实 token 组，检查两个 rank 的数量、内容、顺序和各 prompt 的独立性。内部元组通过同一个 send 入口逐条执行并等待完成，供已有 run_canary 回调使用。业务的 prompt 列表仍一次提交给 API，绝不转换为串行请求。非 B8 继续原单金丝雀路径。
- `qwen38/bootstrap.py`：仅 B8 接受 2–8 条已处理 token 组，并把完整组交给 configure_product_profiles。其他能力仍接受原来的单条 token 列表。Worker 的绑定、调度、恢复、串行 B1 金丝雀门禁及故障实现不变。

没有修改 `product_batch.py`、`continuous_binding.py`、`serving.py` 或 Native。用户的 `dcat "inject quant.batch_shared_scale"` 格式不变。缺 rank、顺序漂移、重复/非法 token、把普通 profile 改成嵌套 token 组均拒绝。

修复后重新构建三个产品 wheel，保留原候选和所有旧原件，不将旧候选 SHA 写成新包实测身份。最终打包前须取得修复后正式入口的 B8 原件：串行 B1 金丝雀、八题同时提交、两 rank 的实际 batch frame、消费、clean、逐 choice index 恢复、审计归零。其余文本队列仍不自动续跑；负责人手动实跑时填报告。

## 修复候选的正式入口实测

源码提交 `8d8a378b81395a0d82e7151fc2a1cfe0f90be634`；A2 Qwen3.8 W8A8、0.26、TP2，窗口 `r2-batch-1796368155448182609`。原件 SHA256 `49314c8d566a573795b6801ccd7f13605f42bb480f72a16a2a70ce1558a374d8`。

show、baseline、inject、fault、query、clean、health、audit 全部 exit 0。两个 rank 的八份真实 token 内容/顺序一致。实际 batch frame 大小为 1、8、8、8、7；首帧单请求、第二帧混合 prefill/decode 不注入，后三帧 eligible。每 rank 去重 applied/consumed/restored 均 912，failed 0；changed 分别 910/908，合法小于 applied。去重 changed_elements 分别 14322707 / 14503456。原接口逐请求参与计数 applied 为 6992，不与去重调用数混用。

按 token SHA 和同一响应 ID 的请求索引关联八题：choice 0、3、4、5 回答变化，全部八题 health 与 baseline 精确一致。两 rank 的租约、owner、binding、wrapper 全部归零，临时许可不存在；窗口结束后隔离解除。

金丝雀证据边界：原有有界宿主回包不保留逐轮完整 schedule。保留的实际 token 组、既有 Worker 严格 B1/顺序门禁通过以及恢复 canary_exact 共同构成证明；不声称有未保存的逐轮调度原件。详细逐请求/逐帧数据见 special-profiles-evidence.json。
