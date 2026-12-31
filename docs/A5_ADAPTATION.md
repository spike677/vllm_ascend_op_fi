# Ascend950 算子适配和签认

[首页](../README.md) · [部署](../MANUAL.md) · [开发](DEVELOPER_GUIDE.md) · [机理](ARCHITECTURE_AND_41_MECHANISMS.md) · [宿主](TOOLREPOSITORY_INTEGRATION.md) · [A5](A5_ADAPTATION.md)

## W18 通信与分派

普通 TP SUM 对本秩 BF16 部分和按峰值除以 127 量化，按最近偶数舍入，再以 BF16 交给原生规约。A5 启用量化通信时，Q4、V4.1 与 Muse 共用 `a5_comm.Wire`，只在首次发送前替换私有消息。MXFP8 保留块指数，INT8 向零收粗原生码，求尺度的 MAX 保持不动。核对 `before_send` 和原生结果的首读，量化引擎退回普通规约时单列。

0.35 增加 Q4 和 V4.1 两种通信引擎各两个入口，另保留 Muse 路径。三套镜像都按多专家排序构造非自逆置换。MoE 只声明真实可绑定的 AllGather、AlltoAllV、MC2 和路由侧 FusedMC2。历史占位名不授予新分支能力。A5 物理执行仍待签认。

## W16 历史映射检查与设备范围

标准 FIA 页宽与查询分段限已核验的 BF16 分页路径。A5 的量化分页和 FP8/MX 投影不计这两项和 #34 的物理命中。

0.30、0.32 和 0.35 三个 A5 镜像共完成 288 个无卡模拟周期。0.35 复核打包缓存路径的输出残差。物理 A5 执行仍待现场确认。

0.35 A3 镜像 154016730f23 另做八秩 CPU 张量模拟，覆盖无映射、一维逻辑到物理置换、Ascend 周期表与门控已映射四条路由路径。每秩检查实际 fused_experts 与 MegaMoE 入口，保留容量不可见负例。模拟替代了物理核、集合通信和调度，不能据此签认 A3 实卡。

## W13 的输出读者和融合边界

W13 在 0.35-a5 镜像中调用 `MixedQuantPackedCacheOps.qsmla`，用 CPU 张量模拟 `hc_post` 首读。`attention.destination_misdirect` 在这条路径命中 1 次，失败 0 次，原始残差不变。打包 KV 只决定缓存读写布局，输出残差机理按真实消费者单独判定。

W13 延续 W12 的验证方法，单独核验 `FusedMC2CommImpl` 向 `cann_mega_moe` 传入的专家 ID 和权重，路由可观测时可验证 #13。该路径内的 #7b 合并权重仍不可见。`DeepGemmFusedMC2CommImpl` 未暴露的读边继续返回 `FUSED_SOURCE_UNEXPOSED`。下表记录 W11，不表示物理 A5 已验收。

## W11 的 A5 证据分层

> 0.5.0.dev2026122904 已适配 Ascend950 的部分算子。物理 A5 执行次数为 0。黄区 A2/A3 继续以 W10 联调。

### W18 真实镜像，模拟算子

| 社区 ARM64 | 自有/继承 | 投影 | MLA/QFA | MoE | 量化 SUM | 周期 |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30.0.post2-a5 | 45 / 7 | 60 | 8 / 8 | 12 | 0 | 88 |
| 0.32.0rc1-a5 | 45 / 7 | 60 | 8 / 8 | 12 | 0 | 88 |
| 0.35.0rc1-a5 | 46 / 10 | 80 | 8 / 8 | 12 | 12 | 120 |
| 三镜像汇总 | 分版核对 | 200 | 24 / 24 | 36 | 12 | 296 |

SoC 260 → A5(3) → FP8_OPTIMIZED。核对方法归属、描述符、参数和调用边。0.35 有继承变动与额外索引元数据，不能只按方法名放行。镜像 ID 前缀依次为 d123d58e4d98、04c836f810f4 和 505649915d5c。

两个入口各 148 个周期。service_entry.run 经过启用、首读、查询和清理。200 个低精格式投影周期走 Worker 绑定和镜像真实 apply，另 96 个周期核缓存、路由、通信。CPU 张量与模拟算子替代设备，控制与通信使用进程内回调。未运行 A5 EngineCore、HCCL 或图模式，无法推导数值性能。

### W11 历史证据单列

离库 CPU 824 + 31 = 855 项通过，37 个缺模块反例均拦截。另有 q4、0.32、0.35 各 A2/A3 共六套无卡预检。124 A2 三窗共 14 代，0.32 和 0.35 的 V4.1 四层各 6 代，另有 Qwen4 双 DP 跨线 2 代。

302 条逐周期记录由 288 个模拟周期和 14 代 910B4 组成。3 个镜像 × 18 个 Role 的 54 行矩阵中，零周期角色只代表分派或源码核查。投影描述能解析，也不能替代设备执行。

来源　W11 A5.md、cycles.csv、operator-matrix.csv、checks/a5.json 和 checks/v41.json。

## A5 浮点投影与重载

入口位于 fault_injection/b3/bindings/。a5_device.py 负责 active、review、require_edges 与 exposed。先核真实类、继承方法和读边，再进入五个算子模块。

### 数值域与表示域

| 投影方案 | 数据与尺度 | 首读与还原断言 |
| --- | --- | --- |
| w8a8_mxfp8 | E4M3，连续 32 值为一组，使用 E8M0。 | 核实分组轴和读者使用的指数。禁止直接扰动指数的整型位图。 |
| w8a8fp8_dynamic | E4M3 配逐通道 FP32。 | 逐通道形状、激活、权重与分片一致。 |
| w4a4_mxfp4 | 每字节两个 E2M1，先低后高半字节。 | 非目标半字节保持不变。恢复按原字节逐个区域比较。 |
| 0.35 fp8_block | 原生 FP8，128 块 FP32 尺度。 | 核对块边界、转置、视图重叠和派生存储。 |

### 跟读函数

a5_float.py 的 raw、decode、encode 负责位表示与数值互转。scales、store_scale、layout、activation 对齐尺度与激活。uint8 只用于编解码和字节对照。不要把 FP4 码字当成带符号 INT4。

a5_projection.py 依次查 scheme、fmt、producer 和 validate。fields 与 derived 识别相关存储，原生 StreamLease 流式写入并在重载后逐字段核验，consume 核对 npu_quant_matmul 实际接收的激活、尺度与权重。清理覆盖派生字段并核对非目标位。

### 验收分母

FP8/MX 系列模拟不包含 W8 提前反量化或 BF16 输入转 FP16。每个可用格式覆盖 #2、#9、#10、#15、#11、#20 文本、#21 尺度、#31 两项和 #37。每种格式 10 项 × 2 个入口。前两镜像各 60 个周期，0.35 共 80 个。

分组 MXFP8、MXFP4 仅另验 F36 的 GMM2 尺度读边，没有新增专家持久写权限。融合 SwiGLU 内部值不能借线性层名义改写。

## A5 缓存、路由和通信

### 两类存储不能混用读者

| 模块 | 验证路径 | 拒绝条件或证据边界 |
| --- | --- | --- |
| a5_cache.py | MixedQuantPackedCacheOps 的 PackedRead.publish、prepare、consume 对应发布、目标确认和 qsmla 首读。每槽 544 B 为 512 个 E4M3 和 16 个 BF16 尺度。 | 压缩流 320 B 含 256 B FP4 与 32 个 BF16 尺度。索引含 64 B FP4 和 4 个指数。后两者仅核布局与探针，首读限独立窗口。 |
| a5_paged.py | QFA PA_NZ 的 Pages.row、values、gather、edits 配合 publish 和 read。检查五维 K/V、六维 E8M0、页距与底存储。 | K 逐令牌，V 每 32 令牌共享尺度。#40 尺度不等时拒绝。未开放滑窗或跨层共享缓存。 |
| a5_comm.py | 0.35 的 Wire.exchange 在 all_to_all_single 前按原指数重编码 Mxfp8AllReduce。Wire.sum 对 QuantizedAllReduce 的原生 INT8 码降精度。 | 保留同步尺度的 MAX。融合矩乘 ReduceScatter 不代表完整 SUM，#38 必须零命中。V4.1 与 Q4 各核对两种发送路径的 Python 首读，物理规约仍待现场验证。 |

14、#40、#41 在真实读者核验后恢复本秩原字节。#28 仅在可见因果键可证时改私有输出，属效果代理。#7 容量和 #13 路由只在有明确映射的 AllGather、AllToAllV、MC2 收录。采样过滤分派探针不计 #24 注入。

### 遇到融合黑盒

FusedMC2、0.35 DeepGemmFusedMC2 以及 split_qkv_rmsnorm_rope、_add_rms_norm_dynamic_mx_quant、fla_gdn_prefill、fused_gdn_gating 隐藏的目标，按 exposed 的 FUSED_SOURCE_UNEXPOSED 局部拒绝。要求零命中、不崩溃。融合 MoE 有拒绝回执，其他核内临时量按不可见处理。

> 物理签认须留存 Ascend950、镜像、驱动、CANN、量化与清单摘要。无钩基线后以双入口验证长短序列、槽位、半字节、多秩发送与拒绝反例，核四项资源归零及新请求。单独归档，不能沿用 A2 签认。
    
## 从分派跟到读者

| 文件 | 检查入口 | 失败反例 |
| --- | --- | --- |
| [a5_device.py](../fault_injection/b3/bindings/a5_device.py) | active、review、require_edges、exposed | 看似同名，实际继承实现或读边已变 |
| [a5_float.py](../fault_injection/b3/bindings/a5_float.py) | decode、encode、store_scale | 改低半字节时污染相邻 FP4 |
| [a5_projection.py](../fault_injection/b3/bindings/a5_projection.py) | validate、FloatLease、consume | 派生尺度遗失或者 QMM 读到另一块存储 |
| [a5_cache.py](../fault_injection/b3/bindings/a5_cache.py) | PackedRead.publish、prepare、consume | 把合并压缩流当独立窗口 |
| [a5_paged.py](../fault_injection/b3/bindings/a5_paged.py) | Pages.edits、publish、read | 跨组 V 尺度不同而尝试交换 |
| [a5_comm.py](../fault_injection/b3/bindings/a5_comm.py) | Wire.capture、exchange、sum | 把 MAX 或非完整规约当作业务 SUM |

## 分支次数与两个入口

每行计入一次启用、真实 Python 读边、查询与清理。受测算子和跨秩通信由替身驱动。各列数值按 W11 模拟证据计算，任何一格都不代表真实设备性能。

| 分支 | 0.30 | 0.32 | 0.35 | dcat | registry | 合计 |
| --- | --- | --- | --- | --- | --- | --- |
| `W8A8_MXFP8` | 20 | 20 | 20 | 30 | 30 | 60 |
| `W8A8FP8_DYNAMIC` | 20 | 20 | 20 | 30 | 30 | 60 |
| `W4A4_MXFP4` | 20 | 20 | 20 | 30 | 30 | 60 |
| `mixed_mla` | 8 | 8 | 8 | 12 | 12 | 24 |
| `all_gather` | 4 | 4 | 4 | 6 | 6 | 12 |
| `all_to_all_v` | 4 | 4 | 4 | 6 | 6 | 12 |
| `mc2` | 4 | 4 | 4 | 6 | 6 | 12 |
| `fp8_qfa_pa_nz` | 8 | 8 | 8 | 12 | 12 | 24 |
| `fp8_native` | 0 | 0 | 20 | 10 | 10 | 20 |
| `a5_mxfp8_reduce` | 0 | 0 | 2 | 1 | 1 | 2 |
| `a5_int8_reduce` | 0 | 0 | 2 | 1 | 1 | 2 |

## 物理 A5 签认单

- [ ] 记录 Ascend950 设备、驱动、CANN、镜像 ID、TP/DP/EP 真实组、每秩权重格式、清单与 wheel 摘要。另留无挂钩基线。
- [ ] 在隔离实例使用场景 1。逐个格式、短长序列和入口复验原生量化、实际通信、缓存槽、非目标半字节及派生尺度。量化 SUM 另核 MAX 未动。
- [ ] 每个适用项要有写前、注入、真实首读和恢复证据。以不可见融合、错误布局与 V 尺度错配做反例，要求无命中且进程健康。
- [ ] 验证同代全员停止和资源归零。保留逐秩恢复摘要及复发响应，按物理硬件单列结果。缺任一项继续标注未签认。

[CPU 测试源](../tests/product_tools/test_a5_operators.py)可提供反例。设备实测请使用 [W11 对应的部署包](../MANUAL.md#versions)，不要混用 W10 清单。
