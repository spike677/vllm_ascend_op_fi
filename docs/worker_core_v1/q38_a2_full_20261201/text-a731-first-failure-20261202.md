# 文本独立窗口首轮失败

窗口 `/home/dcat-q38-full-20261201/p1-1796204868069529862` 已结束：exit 1，573.146 秒；2026-12-02 17:57:33（北京时间）撤销隔离。没有遗留后台回归进程。原件拉回 `evidence/text-a731-first/`，逐文件路径和 SHA 在 sources.json；独立审查 text-a731-first-review.json 保持 NOT_PASSED。

## 真实执行范围

external.row2_faulty_requant 三循环原件完成，166.382 秒，两个 owner、第三循环同 owner。但共享服务没有最终 closing，不能登记，也不计为最终通过。

第二项 external.row14_int8_token_post，6.598 秒，ScalarCollector 调用真实 PersistentProductClient.capabilities() 被 EXTERNAL_V2_PRODUCT_CAPABILITY_UNREVIEWED 拒绝；尚未调用本项 enable。工具 finally 随后调用 disable 又出现 PRODUCT_NEW_ATTACHMENT_REQUIRED，原始异常链保留。

冻结的 src/demoncat/runtime/vllm_ascend/worker_extension/persistent_cli_capabilities.py 的 NAMES 只列四个权重变体，不包含第14/40行的10个KV变体。这是真实产品能力入口缺口，不能靠工具伪造 capabilities。负责人已批准明确加入这10项，补负例并重新冻结；重新冻结之前先完成49项真实 capabilities 与 dcat list/show 普查，其他产品缺口汇总后另报。

## 失败恢复工具

两rank审计通过后，工具将重新安装的金丝雀 baseline 当成有历史参考 statistics 的 closing 行，导致 FULL_LOGITS_NOT_BITWISE_RESTORED。旧工具只在检查成功后保存恢复原件，因此此次失败后的金丝雀没有落盘，不能证明数值真的变化，也不能追认精确恢复。窗口已经按失败停止，后续项未运行。

修正仅在 tools：独立 baseline 直接核对所有真实请求/位置、前缀、图片身份、有限性、完整 logits SHA 和完整 hidden SHA；带 CPU 参考的 closing 继续用原审查器。缺rank、缺行、非有限或任一字节指纹变化均拒绝。恢复检查和服务 checkpoint 的失败原件也在 finally 保存。固定镜像CPU记录 `cpu-1796205640549423900.json`：17/17通过。尚待新NPU窗口验证。

## 后续

独立8K窗口 `/home/dcat-q38-full-20261201/p1-1796205494857603404` 已完成，源码清单 c1ad92fa9fa9ea5d1986e5f98dcdab18fd0860362799762c691238733f04607f，exit 0，590.047秒。三循环及服务收尾独立审查通过，未再出现OOM。这只是旧身份57943a09下的开发验证；重新冻结后必须重跑。文本前5项尚未完成，不给剩余耗时估算。

## 冻结登记门禁的第二处缺口（CPU确认）

第12行 admission 已支持目标词表不属于本 rank 的守卫；但 dcatpfi_tools/consistency_gate.py 对三循环的 product_effect_raw 仍无条件要求每个 rank eligible > 0。CPU 用已有 VocabGuardAdmission 夹具，把原来错误写成 rank1 也有32次注入的三循环计数改成真实合法语义（observed=32，其余7项0，TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK，目标token10/11/12位于rank0区间），并重新计算所有引用SHA，得到 CONSISTENCY_CYCLE_COVERAGE_UNPROVEN。原有测试的 admission 是零写入，consistency-product 却是正写入，因此此前没有覆盖此矛盾。

这需要产品审查器修正；不能通过把rank1计数改成注入成功或绕过consistency_gate完成登记。负责人已批准同一轮修正：仅 LM-head 可凭实际词表归属、完整守卫观测和零写入计数通过；其他能力仍要求 eligible > 0。已修正测试夹具并加入假守卫、假写入、错误目标、无调用等负例。

## 原件 hidden / logits 复核和工具收尾

`text-a731-canary-review.json` 对初始独立金丝雀与 row2 三循环的 before/after 金丝雀核对：两个rank、hidden/logits，共24组逐位置完整SHA一致。logits四个前缀为 f56dc907、46009d4e、0aa2a0b4、69ca351c；hidden为82267ce6、0ae57726、81dfba6e、d4618287。

注意：保存的 failure-guard-canary.json 是机制开始前的参考，不是失败后新发请求的观测。旧恢复工具在校验抛错时没有落盘后者。因此现存原件证明 row2 运行期间金丝雀精确一致，不能追认失败后或整个服务收尾已通过。旧窗口仍保持 NOT_PASSED。

工具已补：enable尚未尝试且attach只读时不调用disable；观测器可选清理在未安装时返回ABSENT_NO_ACTION，严格取证close仍拒绝不存在的观测器，不伪造恢复原件。修复后的失败观测在finally落盘。
