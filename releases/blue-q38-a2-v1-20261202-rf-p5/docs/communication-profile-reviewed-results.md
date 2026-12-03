# 通信 profile：R6 三循环及收尾审查

两项均完成 A2 / Qwen3.8 W8A8 / 0.26 / CANN 9.1 / TP2 / eager，实际范围为 max_context=1024、max_num_seqs=1、max_tokens=16。先原生 HCCL，后通信入口；同组 Worker、两个 owner、A/B/B 三循环。尚待 RF 新进程证明及 L3，不能提前登记正式资格。

| 变体 | 每 rank 首循环 applied | 每 rank 后两循环 applied | failed | ΔNLL | PPL 比 | 用例耗时 |
|---|---:|---:|---:|---:|---:|---:|
| external.row38_hccl_int8 | 33024 | 各16512 | 0 | 0.21078621 | 1.23464837 | 965.330s |
| external.row38_entry_int8 | 33024 | 各16512 | 0 | 0.20665857 | 1.22956269 | 908.162s |

首循环还采集同前缀强制 decode 的离线效果，故应用次数高于后两循环。所有 eligible 调用均 attempted/applied/consumed/restored；changed 可小于 applied，表示写入值恰好相同，不能计为失败。详细八项计数按 rank/循环见 JSON 和原件。

两项实际目标均为通信拦截站点1处，调用数量不是站点数量。原生 HCCL 和入口代理的语义分开保留，不能互称同一个原生硬件故障。首次 token 分歧位置均为1，文本改变，完整 logits 无 NaN/Inf；16-token 输出仍被截断，不作回答准确率评分。

API prompt 的匹配故障位置没有采集，delta 留 null（API_PROMPT_MATCHED_POSITIONS_UNAVAILABLE）；上表 ΔNLL/PPL 来自240个同前缀强制 decode 位置，不能冒充 API prompt 指标。不做 E1–E4 分级。KL/JS、top1、排名、相对 L2、非有限数和 answer_review 全字段见 R6-communication-effects-census.json。

窗口正常 exit0，最终服务收尾重新核对两项均通过，隔离已撤销；实际安装477个源码文件核对通过。所有依据和 SHA 见 R6-comm-window-final-review.json、各项 originals-index.json。
