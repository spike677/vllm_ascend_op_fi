# 第 34、39 行的离线检查

本记录限开发树 CPU，未修改 dev32 已安装制品，未开放目录项，也未授予资格。数值参考见 [15 组对照](matmul-reference-cpu.json)。

## 第 34 行

输入为 FP32 乘积和同一真实加数。对比加偏置后转 BF16 与先转 BF16 再加偏置，使用乘积 256 到 260 和偏置 −256，得 [0,1,2,3,4] 与 [0,0,2,4,4]。用舍入后的输出减去偏置不能重构前者。必须另查真实输入形状、分派、加数、转换边界、编译和在线执行记录。不能据此推断已触发指定融合。Qwen4 merger.linear_fc1 与 V4.1 aligner.w1 的视觉加数留待视觉批次检查，文本归约或 HC 加法不代替该检查。

## 第 39 行

历史 transform.py 与当前 service_matmul_ops.py 的 SHA 见对照原件。另核 fault39_core.h 的权重符号沿 K 轴排列，SHA256 为 a06c3d94415d2611fdb2854faba6db44476f5f7579a984f56fbb4e0d40ab9c3f。对于 K 为 2048、4096、5120 的半正半负完整点积，幅度 2^59 的乘积均有限，实数和为零，顺序前缀越过 FP32 上限。2^58 是低档对照。K 为 2048 时 block1024 与半正半负重复。这个计算没有给出硬件分块与累加类型。

| 候选 | 已知依据 | 下一次要实测的事实 |
| --- | --- | --- |
| Qwen4 词表头 | qo28 的 TP2 分片每秩 124160×2048，BF16 紧凑视图为 485 MiB | 实际底层存储、输出精度、调度的有效行、真实投影算子、汇聚和工作区 |
| V4.1 词表头 | vo28 的 64640×5120 至少需要 631.25 MiB | 超出单块 512 MiB 边界，保留排除记录 |
| V4.1 wo_b | TP2 预计 5120×4096，约 40 MiB | 实测 ND/NZ、行并行组、归约与 hc_post，排除预热和无效行 |
| V4.1 wo_a | TP2 预计 4×4096×1024，约 32 MiB | 实际三维 BF16 调用的排列参数、FP8 分支、wo_b 首读及两层补齐 |
| V4.1 A3 完整 TP8，优先 wo_b | 仅当本秩 G=1、o_lora_rank=1024、BF16 ND 时，W[5120,1024] 紧凑约 10 MiB | 核普通行并行的本地完整 K、写回转换、TP 归约、hc_post 与真实有效行。wo_a 为备选，现场待验 |

在 v0.32.0rc1 的 A2、A3 安装源码中，ascend_config.py 的 FinegrainedTPConfig._validate_preconditions 要求独立输出组启用时 TP=1、图模式、PD 解码消费端，且不支持 PCP 大于 1。目标 TP8 eager 优先核普通行并行。models/deepseek_v41/model.py 第 438 行构造 wo_b，第 900 行消费注意力输出。attention/dsa_v1.py 第 2569 行为普通分支。实装有补丁时重新核对。K=1024 时半正半负取 2^59 不越 FP32 上限，通用计算选取 2^60。block512 与 block1024 都与 half 同排列，不重复统计。跨秩归约后首次出现非有限不能归因于本地累加。

私有输入覆盖一整对视图，不能声称只改一个元素。当前实验限定可证明每行有效的计算。检查实际参与组、源端有效行、底层存储、分派和副本预算。投影输出及算子工作区另留容量，任一不明均不试写。归约后非有限仍须排除写回转换的影响，截 K 和输出置 Inf 另列。

## 复核

18 项 CPU 用例通过（含 TP8 本地 K 对照）。分组算子桩首次返回非连续输出，触发 RANGE_DENSE_BF16，随后明确提供连续对照，维持原连续性检查。实际调度的参数与声明分别校验，错置换、偏置和错误拆分因子均受拒。仅 CPU 和接口层证据，尚无本轮设备命中。

## 第 34 行的注册与调用边界

[四栈逐文件索引](matmul-source34.json)保留了文件摘要和行号。A2 与 A3 的 Triton matmul.py 在两模型中均为同一份。addmm 的一维偏置、α=β=1 分支把偏置转换为 FP32 加到累加值后写回。另一分支先生成 matmul_persistent 结果。linear_batch_invariant 先接收 linear_persistent 输出再加 bias。后者的转换边界需结合实际输出类型核实。

Qwen4 的 batch_invariant.py 第 167、200、215 行与 V4.1 的第 135、163、178 行显示，启用批不变配置后仍受实际后端约束。Triton 注册 addmm，只有缺少相应 AscendC 实现且有 Triton 时才注册上述 linear。蓝区驱动清除继承的 VLLM_BATCH_INVARIANT，框架配置仍可在启动时设置。既不强开该选项，也不将静态函数当作已分派。缺原形状、原编译开关和两套构建对照，MatmulAtomicAddUbFusion 保持未证。

两款视觉入口已核到代码。Qwen4 主 merger 有带偏置的列并行投影，后接 GELU。V4.1 图块经补边和 unfold 后进入 aligner.w1，后接 GELU。第 5c 组需用实际图像核图块归属、分片、偏置是否外置和首读。纯文本词表头的无偏置调用不能补足此项。

## 第 39 行分派复核

Qwen4 A2 的 vllm/model_executor/layers/utils.py 与已验头部适配器核验的 d53561bf97e6… 一致。88–94 行的默认分派调用 torch.nn.functional.linear。需独立核对实际权重、底层存储、算子、汇聚输入及有效行。此前第 19 行记录的汇聚接收了逆序重算结果，不能用那次结果替代原算子在本轮的观察。

V4.1 的 A2 和 A3 安装源码在以下三处分别同摘要。attention/dsa_v41.py（9ac07cd6f964…）483–489 行按隐藏状态的首维补齐，749 行起另有无元数据的预热调用。attention/dsa_v1.py（ec7fc82f7ea3…）2448–2473、2501–2570 行按实际精度选择 wo_a 路径。普通分支重排后调用 wo_b，再写入 projected。独立输出组还有交换和 reduce-scatter。ops/linear.py（28a0e5ec9ac3…）49–71、107–143、386–394 行显示，权重可换格式，行并行可以走 custom_op。即使 unquantized_gemm 注册函数内部使用 linear，外部只观察到复合算子时仍不得认定已核实内部 mm 或底层 ABI。

## Qwen4 A2 实际只读分派

[qobs33](qobs33-review.json) 归档 SHA256 为 a1109cea2a90e53c181f31d936039c1a6b7eb05ae375c9ca278f772b199d28c9。两个 Worker 各有 45 条调用，按带身份的请求前后快照截取业务段，排除预热、流式、取消及聊天。1、3、8、1 路请求在每秩分别为 4、6、6、4 次词表投影，实际有效行计 4、12、32、4。八路的调用出现了 1、7、8 三种宽度。共 20 次，52 个位置，所有行均有效。

每次控制点均为 language_model.lm_head，UnquantizedEmbeddingMethod 无偏置，实见 aten.linear.default，原址本地输出进入汇聚且 vllm.all_gather.default 实参 0 与之同视图。权重 BF16 ND，形状 [124160,2048]，步幅 [2048,1]，底层 508559360 字节（485 MiB）。只验证到可见分派和读者。未观察 Native 符号或累加器。

保留原始 RANGE_MM_DISPATCH。dev33 检查只接受 aten.mm；相同 CPU 运算在推理模式下可直接分派 aten.linear。后续检查按真实算子分别核实直接权重和转置视图，拒绝额外偏置。新增 CPU 反例覆盖形状相同的方阵转置。dev33 未留底层实参视图的独立核验结果，不能离线追认该校验通过。

## V4.1 A2 实际只读分派

[vobs33](vobs33-review.json) 归档 SHA256 为 fb04badda8eca6375a5af4b8fce142811710d2ae8cb27dc11324af3a07e8faae。第 0 层 SWA，四波分别实测 4、5、5、4 次，每秩有效 67、198、529、67 行。18 个调用中，实际行数、注意力输出行、隐藏行和 wo_b 实收行均相等。只在这些输入中未见补齐差异。

- wo_b 权重为 BF16 ND [5120,4096]，底层 41943040 字节。实际调用 vllm.unquantized_gemm.default，随后 vllm.all_reduce.default 实参 0 与局部输出同视图。投影目标被 copy_ 写入，hc_post 首个实参同址。仅证明调用和地址关联，未做归约值参考和跨流完成见证。原只接受 mm 的观察器报 RANGE_MM_DISPATCH。下一版检查绑定已核实的量化方法源码、实际算子和完整签名，保留 Native 未证边界。
- wo_a 权重为 BF16 ND [4,4096,1024]，底层 33554432 字节。观察到 npu.npu_transpose_batchmatmul.default。缺 Python 调用参数见证，保留 RANGE_WO_A_DISPATCH，仍为备选。A3 完整权重未由这一小样验证。

## 停服日志

[七个窗口的时序和原件摘要](projection-shutdown-review.json)按实际日志行核对。vobs33 第 305 行完成测量，第 306 行开始停服，323 行 MPClient 结束，331 行出现 EngineDeadError，337 行 HTTP 应用完成关闭，338 行资源跟踪器发出共享内存清理提示。无插件 plainvm7 与 vs32、vse32、vsl32 也在 MPClient 结束后出现相同异常。plainv2 和 qobs33 仅见资源跟踪器提示。七窗退出码均为 0。控制器使用独立容器、--shm-size 8g 和 --rm。仅记录观察顺序，未逐块证实回收或确定框架根因。两次新窗结束均复核卡 2/5 健康且无进程，无残留任务控制器。
