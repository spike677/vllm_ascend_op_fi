# Qwen4 MoE 输出到 HC 的接线补齐

本次放行 `mlp.contribution_loss` 的完整 MoE 输出边界。`Qwen4ExpSparseMoeBlock` 继承的 forward 完成 routed/shared expert 结果和 TP 处理后返回输出；现有置零原语仍生成私有替代张量，不改共享权重、HC residual 或 injection。

五条后续分支已列入 S2 与组合图：下层 PLE 前 combine、下层 combine_and_mix、deepstack 前 combine、PP 发送前 combine、最后一层 final mixer。此次部署 PP=1、非 SP、纯文本；运行时逐层核对类、函数、层集合、HC 准备状态与几何。eager 范围内 HC 走 `qwen4_exp_ascend_hc_combine_final`，完成算子后才确认 block_output 被消费；异常不计消费，未知源码和签名不给证明。图捕获和分解 NZ 路径不在此项范围内。

这不是内部 SwiGLU 或 Norm 故障。它们现有名字继续拒绝，后续代理需要独立边界。不能因为 MLP 输出接通而将这两项计为完成。

关闭沿用全部 Worker 排空与 QSA/indexer/GDN/PLE 原位重置；证明不足时按有限恢复策略重建。A2 结果到达后单独登记。

无设备检查第一轮发现旧 ASGI 测试夹具只返回 control members，缺 C2 data_members 和 local_rank。两条用例因此拒绝。只修夹具，不修改控制门槛；原件保留在 p3-core-hc-moe-r1-20261212。r2 产品字节与 r1 一致。
