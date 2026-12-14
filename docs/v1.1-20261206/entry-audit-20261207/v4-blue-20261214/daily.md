# 12 月 14 日开发进展

| 蓝区小样已通过 | 只能在黄区确认 | 尚未实现或待测 |
|---|---|---|
| 官方 0.30 A2、V1、TP2，第 18 行每 rank 448 次写入及读取，W8A8 代表项每 rank 4 次真实 QMM 消费，恢复结果均与基线一致 | 这两次是蓝区 0.30 对照，不增加黄区任务 | W8A8 使用开发探针，不作产品登记 |
| V4.1 四层裸服务，64 和 1184 输入各生成 4 个 token | A3 差异路径、8 个 Worker 实机控制、真实权重加载与效果 | V4 小样和 V4.1 故障实测。四层裸服务未启用 Engram |

## 仅有的三类现场确认

1. A3 差异路径。V4 的通信入口 b3.row38.communication_quant.entry 需要确认目标 TP all_reduce 仍可见，EP8 的路由、共享专家及融合可能绕开该入口。generic.logits.random 的观测边界为汇聚后的 logits 到贪心选择，不经过这些分支。V4.1 首版预测无预计开启项，新增试验另列，不能据此声称通过。
2. 八进程实机控制。CPU 不能代替实际调度器排空、跨进程 RPC 与 HCCL。现场只对照各 rank 的词表、KV、专家及组成员数字并核对生命周期。
3. 真实权重加载及效果。dummy 不覆盖真实权重布局、路由分布及回答质量。

## A3 源码核对

逐文件 SHA、行号及策略见 v4-hardware.json、v41-hardware.json。两份官方源码均未声明 CANN_MEGAMOE_SHARED_EXPERT_FUSION 和 MM_REDUCE_SCATTER_BF16。共享专家还受 mix_placement 影响。A3 有 CANN_MEGAMOE、MOE_DISPATCH_EXTRA_ARGS、MC2_FULLMESH_V2_COMM，A2 没有。ascend_forward_context.py 在 0.30 第 297–334 行及 0.32rc1 第 312–349 行选择通信方式。A2 的 EP8 小于 MC2 所需的 16。A3 的 FUSED_OR_CAPACITY 仍取决于 enable_fused_mc2、规模、MegaMoE 和 token 容量，可能走 FUSED_MC2、MC2 或 ALLTOALL。不能从镜像名推断命中。RMS_NORM_CAST 在 0.30 仅 A3 具备，在 0.32rc1 两者均具备，还要看 custom op 开关。matmul+RS 要核对 TP≤8 以及图融合配置，eager 不能证明图融合。

V4 的 0731 [公开元数据](https://modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8/files) 只取 config 和量化描述，哈希锁在 micro_1214.py。四层取 0–3，保留 3 层哈希路由及首层非哈希，压缩比 0、0、4、128。未加载真实权重。黄区不再使用周末 ZIP。

量化窗口记录中 quant-r1 被审批拦截，isolated-r1 卡位预检退出，isolated-r2 启动器 PID 检查未过，仅 isolated-r3 有推理结论。启动前检查 NPU 进程、设备句柄、Docker 所属和磁盘，禁用抢占。
## 09:56 更新

| 蓝区小样已通过 | 只能在黄区确认 | 尚未实现或待测 |
|---|---|---|
| V4 四层裸服务两种长度通过。两个开发项均恢复，TP2/EP2 实测两 rank 的几何与预测逐字段一致 | 通信入口是否在 A3 融合后可见，八卡控制与真实权重效果 | V4.1 实测中 |
| 实际控制脚本启动 8 个 CPU 子进程，两个模型各 TP8、TP8+EP8 共 24 个正负例通过 | 真实 RPC 排空及全组身份需要现场进程 | CPU 仅模拟传输、调度和模型 |

V4 基线为 14316、93、14316、93。logits 替换后四个位置均为 15700，每 rank 写入和读取各 4 次。通信入口每 rank 32 次，改变 3947291 字节，输出 token 不变。两项均恢复为基线。首轮第 38 行失败因另有 4 次独立调用，复测栈均指向 vocab_parallel_embedding.py 的 _forward_standard，直接调用分布式算子，未经过本次注入点。旁路不计命中。明细在 试验范围清单 v4-trial-scope-r2.json（手工范围，不参与一致率统计）。V4.1 probe-r1 只做本地预检，probe-r2 因端口占用未进入模型测试。
