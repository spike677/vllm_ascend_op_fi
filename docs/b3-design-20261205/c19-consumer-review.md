# c19 消费链修复与验证范围

W17 的 c16：row22 通过；row39 的 16 个故障回答均变化，恢复的完整 logits 逐位一致、审计归零，但每 rank 有 768 次真实消费证明缺失，因此整体失败，未登记。

GDN 实际源码把 in_proj_ba 的结果切成 a/b，再各自 contiguous 后交给融合 gating 读取。prefill 的复制输出拥有新存储；旧跟踪器未保留分支的共同来源。c19 保留每个副本与来源的关联，只有真实数值算子完成后才计消费；复制本身不计。一个事件被消费后清理同源分支，拒绝不同来源混合，保留强引用防止地址复用。

共享改动：fault_injection/b3/runtime.py、opaque_consumers.py、新 consumer_aliases.py。数学注入、Native 二进制、B.2 文件不变。测试覆盖 CPU 的双分支 contiguous、普通与验收模式、无消费者、不同来源同索引歧义；全部 149 项通过。Linux 无设备检查通过，原件见 w17-closed-c19-preflight.json。

W18 顺序：39、22、19、logits NaN/Inf/random、20、12。row39 必须先通过，不能用效果变化代替消费者证明。c19 另含此前已批准的 row17 不对称 padding 和 row26 只读完整形状观测；它们尚无此身份的功能实测结论。

文本截图前还要使用同候选关闭 logits 采集，经 dcat/CFE 做日常检查。daily_formal 工具要求重复基线稳定、异常回答或归因非有限、恢复回答一致、双 rank 消费成立和审计归零；它不生成资格登记，也不声称完整 logits 恢复。

源码清单：b434837a16c887f2240e3add3fb6424a3251f3943e005d53954e3df4eda6bdd4。
ZIP/tar 原件与 Linux 回执的完整 SHA 见 w17-closed-c19-preflight.json。
