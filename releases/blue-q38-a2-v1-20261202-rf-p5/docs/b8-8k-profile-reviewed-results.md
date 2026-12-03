# B8 与 8K：R6 验收部分结果

两项均为蓝区 A2 Ascend910B4 / CANN 9.1.0 / vLLM 0.26 / Qwen3.8 W8A8 / TP2 / eager 的安装版 R6 结果。三循环 A/B/B、真实消费者、字节恢复、资源零和 OFF/health 已按原件审查；尚待 RF 新进程复核及 L3，不授予正式资格。

| 项 | 实际范围 | 实际目标 | 每rank首循环 applied / changed | 效果 |
|---|---|---:|---|---|
| Batch shared scale | max_model_len=1024，max_num_batched_tokens=8192，max_num_seqs=8，4 token | 304 | rank0 1824/1820；rank1 1824/1816 | ΔNLL 0.158347，PPL 比1.17157；首token分歧位置1 |
| row6 clip4096 | 8192上下文部署，4608请求，真实4096阈值，4 token | 16 | 两rank均1024/1024 | ΔNLL 0.102889，PPL 比1.10837；首分歧位置1 |

Batch 后两循环各rank applied=912，changed=910/908；8K后两循环各rank applied=changed=512。所有循环failed=0。changed小于applied为写入后未产生新变化，不是失败。完整hidden/logits与命中指纹按精确规则审查。

Batch 单请求负例不注入；非串行金丝雀被结构化拒绝；缺许可负例和dcat重复操作后资源均零。dcat为实际安装Python兼容入口、验收authority，不代表黄区C++ ELF或正式免许可路径。8K的512-token短请求无写入且输出完全相同，错误阈值和类型在两rank均被拒绝。

B8的prefill API prompt NLL不变，decode效果变化；8K按既定策略不采API prompt scoring，原因记为API_PROMPT_SCORING_NOT_APPLICABLE_8K，仍保留同前缀真实强制decode。两项无非有限logits。4-token输出大多截断，文本变化不是回答正确率结论，不作E1–E4评级。

数据由 B8-8K-effects-profile-summary-r6.json 链接逐rank、逐循环原件和范围。控制审查分别见 R6-batch-controls-review.json、R6-rope8k-controls-review.json；各窗口均正常结束并撤销卡2/5隔离。
