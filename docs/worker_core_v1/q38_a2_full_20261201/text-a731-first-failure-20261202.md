# 文本独立窗口首轮失败

窗口 `/home/dcat-q38-full-20261201/p1-1796204868069529862` 已结束：exit 1，573.146 秒；2026-12-02 17:57:33（北京时间）撤销隔离。没有遗留后台回归进程。原件拉回 `evidence/text-a731-first/`，逐文件路径和 SHA 在 sources.json；独立审查 text-a731-first-review.json 保持 NOT_PASSED。

## 真实执行范围

external.row2_faulty_requant 三循环原件完成，166.382 秒，两个 owner、第三循环同 owner。但共享服务没有最终 closing，不能登记，也不计为最终通过。

第二项 external.row14_int8_token_post，6.598 秒，ScalarCollector 调用真实 PersistentProductClient.capabilities() 被 EXTERNAL_V2_PRODUCT_CAPABILITY_UNREVIEWED 拒绝；尚未调用本项 enable。工具 finally 随后调用 disable 又出现 PRODUCT_NEW_ATTACHMENT_REQUIRED，原始异常链保留。

冻结的 src/demoncat/runtime/vllm_ascend/worker_extension/persistent_cli_capabilities.py 的 NAMES 只列四个权重变体，不包含第14/40行的10个KV变体。这是真实产品能力入口缺口，不能靠工具伪造 capabilities。已向负责人提出最小名单修复、CPU负例、重新冻结和49项全部重跑的请求；批准前不改产品。

## 失败恢复工具

两rank审计通过后，工具将重新安装的金丝雀 baseline 当成有历史参考 statistics 的 closing 行，导致 FULL_LOGITS_NOT_BITWISE_RESTORED。旧工具只在检查成功后保存恢复原件，因此此次失败后的金丝雀没有落盘，不能证明数值真的变化，也不能追认精确恢复。窗口已经按失败停止，后续项未运行。

修正仅在 tools：独立 baseline 直接核对所有真实请求/位置、前缀、图片身份、有限性、完整 logits SHA 和完整 hidden SHA；带 CPU 参考的 closing 继续用原审查器。缺rank、缺行、非有限或任一字节指纹变化均拒绝。恢复检查和服务 checkpoint 的失败原件也在 finally 保存。固定镜像CPU记录 `cpu-1796205640549423900.json`：17/17通过。尚待新NPU窗口验证。

## 后续

独立8K窗口已启动 `/home/dcat-q38-full-20261201/p1-1796205494857603404`，源码清单 c1ad92fa9fa9ea5d1986e5f98dcdab18fd0860362799762c691238733f04607f。该窗口没有纳入后续金丝雀修正；两者均不改变产品身份57943a09…。前5项尚未完成，不给剩余耗时估算。没有因首项完成就宣称文本36项通过。

## 冻结登记门禁的第二处缺口（CPU确认）

第12行 admission 已支持目标词表不属于本 rank 的守卫；但 dcatpfi_tools/consistency_gate.py 对三循环的 product_effect_raw 仍无条件要求每个 rank eligible > 0。CPU 用已有 VocabGuardAdmission 夹具，把原来错误写成 rank1 也有32次注入的三循环计数改成真实合法语义（observed=32，其余7项0，TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK，目标token10/11/12位于rank0区间），并重新计算所有引用SHA，得到 CONSISTENCY_CYCLE_COVERAGE_UNPROVEN。原有测试的 admission 是零写入，consistency-product 却是正写入，因此此前没有覆盖此矛盾。

这需要产品审查器修正；不能通过把rank1计数改成注入成功或绕过consistency_gate完成登记。已单独提出同一轮重新冻结前补齐严格词表守卫和负例的请求。批准前保持原文件字节不变，第12行最终登记阻塞。
