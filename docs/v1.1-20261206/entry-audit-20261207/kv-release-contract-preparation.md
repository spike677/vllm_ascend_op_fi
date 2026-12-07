# C20 页面释放契约准备

候选 ca34。在现有页释放协议外增加实际 Engine 事件与 Worker 本地恢复回执关联，分配器仍由原协议在全部 rank 恢复确认后调用。固定层 control；不改 Runtime.page_notice、SlotLedger、KV 数学或 Native。

每条记录绑定 Engine 实例、Worker boot、实际 TP 成员、请求代际、页集合、调用序号、源码。before_free 的本地回复必须与 Engine 返回的全员回复完全相同，实际分配器返回之后才形成 release_complete。复用当前底座的进程内认证，不接受宿主传入 PASS。证据限 4096 条，超限不准绑定；未开启采集时仅保留在途请求状态。

N-rank 只在本次专用 v1.1 authority 启用，原 B.3 路径不变。CPU 覆盖 TP1/4/8、非连续成员、缺 rank、重复/过期回复、重启/错代、单 rank 恢复失败、allocator 抛错、包装/源码对象改变和证据容量。TP4/8 不声称实机通过。

A2 下一窗口在 ca33 完成后启动：实际恢复屏障开启，先跑 16 条 c22 基线，检查真实 before_execute→before_free→allocator 返回及双 rank 回执，绑定 C20；再以 activation.swiglu_precision 跑 16 条基线、故障、恢复，核对完整 logits 和回答与 c22 逐位一致。请求全过程同步记录释放回执。清理、审计、readiness、关窗原件封存。

这个窗口只证明释放控制协议和已有非 KV 项不退化；不证明 KV 写入后的字节恢复。17 个 KV 名字仍须 C16/C17 与实际 reader 契约，不能因 C20 单项绑定而开放。累计故障通过数不因本次底座绑定增加。下一步在该协议基础上接实际 KV 写入、页/slot 所有者及 FIA/PA 读取，再做真实故障恢复。


A2 ca35-release-w27 已独立复核通过（634.30秒）：每rank 16条baseline和49条regression请求，均完成before_execute→before_free全rank恢复确认→实际allocator返回→after_free。本窗口启用7/38、13/65；SwiGLU 16条三轮完整logits与c22逐位一致，实际消费及clean/audit通过。没有KV故障写入，mutation_recovery_tested仍false。原件包SHA 87b6dc423d40647fa89a32333b62859cdaceec62f7bd1680efbd6ad1b95fa0c3；见ca35-release-independent-review.json。
