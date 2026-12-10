# Qwen4 三通道实测与真实缺口

窗口 `qwen4-w03`，2026-12-10 13:37–13:49，耗时 702.53 秒。使用独立只读 kit r2；未安装注入产品、未注入。原件 1120 个已逐文件校验，归档 SHA256 `6093e925afd76090596e957061fcc167a78481819b34e1b3768956211e366e9b`。数据及来源 SHA 见 [机器可核对记录](p3-qwen4-actual-gaps-20261210.json)。

三通道采集完整，但整个检查不记通过：普通推理三轮的完整 logits 均不一致，采集前后也不一致。三组两两对照各 188 个 rank/call 全部不同，回答不同的请求数分别为 2、5、3。全部被记录的 logits 有限，runner 身份未变，服务收尾完成。差异在观察器安装之前已经存在；目前既不能把它归因于观察器，也不能证明观察器数值无影响。

## 三个通道分开统计

以下均为每个 rank 的事件数，rank 0 和 rank 1 数字相同。它们不能相加为故障消费次数。另有 control 事件 44 条/rank。

| 范围 | dispatch | Python API 包装 | 模块 hook |
|---|---:|---:|---:|
| 全部 | 13893 | 4176 | 4056 |
| QSA 及投影/indexer 调用链 | 3214 | 1120 | 320 |
| MoE 及专家调用链 | 3520 | 2240 | 1920 |

QSA：10 层、4 个执行帧，`ascend_qsa_shared_dynamic_quant` 40 次、`npu_dynamic_quant` 40 次、`npu_quant_matmul` 80 次。动态 API 包装记录了直接 `quant_method.apply`，不再把跳过 `Module.forward` 解释为没有执行量化。QSA 的 200 条 apply/prepare 模块归属检查均与真实模块参数相符。

40 组/rank 的证据明确显示同一 INT8 视图和同一 scale 视图进入主 QKV 与 indexer 的两个 QMM；不是只复用函数。首组在 layer 3、frame 1：producer sequence 1038，QKV reader 1045，indexer reader 1096；INT8 `[23,2048]`、scale `[23]`。`_run_qsa` 的 `PreparedLinearInput` 三个字段完整，现场分支为 `fuse_indexer_projection=false`、`use_fused_qsa_prepare=true`。这仍是只读数据流证据，不是注入后 Consumption 证明。

MoE：`moe_forward_shared`、`npu_grouped_matmul`、`grouped_matmul_swiglu_quant_v2` 各 160 次/rank；40 层、4 帧。调用参数明确关联到对应专家模块（含关键字 `layer`），没有把缺少位置参数误报为归属缺失。现场量化方法为 `AscendW4A8DynamicFusedMoEMethod`，不能套用普通 INT8 权重布局。

## 按技术说明第七节分类

| 对象 | 实测事实 | 分类 | 剩余工作 |
|---|---|---|---|
| QSA 主 QKV / indexer 量化投影 | 每 rank 20 个投影；共享量化值与 scale，两个实际 QMM 可见 | 调用归属及入口适配，非缺少框架实现 | 把量化 provider 接到真实 API/dispatch 入口；按逻辑投影明确共享输入影响范围；逐位置试注入、消费和恢复 |
| QSA 预量化输入 | `PreparedLinearInput` 直接交给 apply；投影 forward 不是实际入口 | 旧注入入口前提失效 | 输入选择器识别完整预量化对象，不能按普通浮点输入误改 scale 或旁路结果 |
| MoE 路由专家 | W4A8 方法和两个融合矩阵计算均存在，真实 layer 参数已记录 | 表示/布局与 provider 适配 | 审查 packed W4、scale、专家分组及输入输出时点；不能把容器 dtype 当作 INT8 逻辑权重 |
| MoE 中的 SwiGLU | 融合 `grouped_matmul_swiglu_quant_v2` 和共享专家 `npu_swiglu` 可见 | 入口与影响范围适配 | 分清路由专家融合中间量和共享专家输出，不能互换后声称原故障契约一致 |
| QSA 主 K/V | 稀疏 attention 读取入口可见；没有建立主 cache 写入、槽位和恢复的完整对应 | 后端/对象/布局/生命周期适配 | 逐项落实对象、page-slot-head-rank、stride/packing、写入时点、实际选中读取、请求/页面归属与恢复；不能把所有带 cache 的张量视为主 K/V |
| indexer raw / compressed cache | indexer 及 metadata 路径可见 | 独立缓存对象适配 | 单列其生命周期和读取者，不能拿它代替主 attention K/V |
| 新的错误稀疏选择/索引故障 | 本轮只采集路径，没有新增故障 | 新对象/配方（若需要） | 另定故障契约与范围；不混入已有 KV 故障 |
| V2 执行底座 | 同 runner 身份、同请求集，三通道按 frame/rank 记录 | 与上述量化/KV 缺口分开 | 只读事实不替代运行时绑定、注入消费和恢复验证 |
| 数值对照 | 未安装观察器的普通请求已经不确定 | 测试环境/计算确定性待定位 | 原件保留；不能用本次对照授予逐位恢复结论或 L3 |

## P3 共同绑定器对现场事实的重放

用固定 `p3-core-r3-20261210` 的 528 文件清单核对源码后，把这次双 rank inventory 与三通道事实送入同一个绑定器。每 rank 生成 20 个 dynamic-quant 投影候选和 10 个 local-column 候选；未加 Qwen4 专用层路径代码。完整角色结果、未知原因与逐位置记录在机器记录中。

这一步是现场原件的 CPU 重放；不是新候选在 NPU 上绑定成功，也未执行角色试注入。QSA 后端/KV 角色仍为空，norm/SwiGLU、Native 宽度等仍有明确缺口。P3-3/4 的 NPU 回执仍待完成。

首次只读窗口 `qwen4-w02` 在普查入口因导出遗漏依赖失败，未启动采集。其 924 个原件和失败结论保留，见 [首次失败复核](p3-three-channel-w02-failure-review.json)；r2 只补导出依赖，24 个已有文件不变，见 [修复字节对比](p3-three-channel-r2-repair.json)。
