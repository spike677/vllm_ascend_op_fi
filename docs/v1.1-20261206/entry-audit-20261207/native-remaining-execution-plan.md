# 剩余 Native 路径

1. ca56 第26行先验证 C26/C27 的原 ABI acquire/copy/consumed/restore 与 C29/C30 的同层 FIA→residual→norm 关联。若共用恢复失败，暂停受影响 Native 窗口，不能凭 audit=0 跳过原字节证明。
2. 第20行 C28：记录真实 norm 返回的 residual、同层 quant.apply 的浮点输入、原 DQ 参数及返回 q/scale，再关联同一次真实 QMM。Native 替换必须针对原连续输入区域；DQ 结束后还原输入，证明 QMM 使用的是该 DQ 实际生成的 q/scale。用原 quant.py 的 QuantMode 和 Native ABI，不新算故障、不改 handler。
3. 第41行 C31：复用已证实的本步 KV writer/slot/head 和 paged FIA 观测，额外证明 Native 写入新 decode V 的每 head 尾32列，真实 FIA 读取后恢复 writer 刚写的新 V。不能用 C20 的旧页快照替代。

每项先 CPU（包括缺rank、误关联、恢复缺失负例）与无设备安装，再实际16组故障/恢复与 c22 原件逐位对照。当前尚未实现完第20/41行契约，不以历史产品通过代替本轮证据。
