# ca53 只读快照修正

ca52实际基线错误：两个rank均不能把NPU张量直接交给NumPy。只读观测器改为detach().cpu()后交给原host哈希函数；不改原writer、SlotLedger、故障数学、配方、门禁或120秒验证请求上限。增加防止设备张量直接进入host哈希的CPU负例。无设备602/602通过。

先ca53-misdirect-in-w44，独立复核后再ca53-misdirect-cross-w45。其余按ca52执行单，7200秒/窗口、空闲卡2/5、/home≥10GiB、不停止其他任务。C15的开发文件未包含在ca53候选中。
