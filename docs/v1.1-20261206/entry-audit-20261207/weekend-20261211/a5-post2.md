# post2 A5 对照与设备验收单

范围为官方 v0.30.0.post2 的 linux/arm64 A3 和 A5。A5 digest 为 `a163eeea83b58f0ceb35a7db17680af06941a54fbb4905ea0640ad46322d4226`。蓝区在 124 上使用 runc、无网络、无设备。没有运行 A5 模型、初始化 HCCL 组或执行加速器算子，不授予 S3 或产品资格。

## 文件和分派

[A5 归档](v0.30.0.post2-a5-a163eeea83b5-s0-r1-pc.json) 的 27,273 个文件与 [A3 归档](v0.30.0.post2-a3-a7ab08f1f7e8-weekend-s0-r1-pc.json) 的 27,512 个文件按相对路径、SHA256 逐一核对。26,913 个字节一致，4 个同名文件有变，A3 独有 595 个，A5 独有 356 个。统计只覆盖提取清单。4 个同名变化是构建设备标记、算子头文件、attn_res_fwd_apt.py 和 AI CPU 内核配置。独有文件大多在自定义算子目录，不能按文件数推断可用算子数量。

[完整差异和引用](post2-a5-vs-a3.json) 由 tools/weekend_lab/post2_delta.py 生成。vllm_ascend/_build_info.py 第 2 行为 A5。device/hardware_profile.py 第 293、333 行分别声明 A3、A5 策略，能力集合对称差为 32。文件中的算子名仅作候选定位。以下路径相对 vllm_ascend。

| 组件 | 可复用 | 需改或核对 | A5 设备验收 |
|---|---|---|---|
| Worker、拓扑与控制 | 3,068 个 vLLM 文件一致，标准 Worker 类、控制协议和逐 rank 审计可复用 | A3 双芯片寻址和全局 CPU 分配改为 DIRECT 和 TOPO_AFFINITY。设备适配器切换到 FP8_OPTIMIZED | 核对本地设备与全局 rank 一一映射、TP/EP 实际组、初始化与故障回滚，少一个成员必须拒绝 |
| Norm、激活与采样 | 沿用角色、形状和真实消费检查 | device/device_op.py:68 和 sample/sampler.py:165。A5 未声明 RMS_NORM_CAST、NPU_TOP_K_TOP_P。不能预设旧融合入口 | 记录实际调用函数及签名，分别验证归一化输出和选择器消费，核对采样行和每个请求的关联 |
| SFA、MLA | 保留分层观察和选择后索引验证 | attention/sparse_flash_mla.py:13–21,74–93 从 cann_ops_transformer 取算子与 metadata。layout_kv 用 PA_BBND，sinks 由调用方持有。attention/sfa_v1.py:176,205,228 的重排、SparseFlashMla 和其他入口分别识别 | 先验证注册，再核对真实 N1、压缩比、索引集合与顺序、原始和压缩 KV 有效长度、sinks 生命周期以及输出消费者。分别跑 prefill 和 decode |
| KV | 复用请求与槽位关联、原件校验及恢复审计 | device/device_op.py:126、attention/dsa_attn_kv_plan.py:28、models/deepseek_v41/cache_config.py:39。区分 FP8 写入、V4 压缩缓存与 V4.1 打包布局。sfa_v1.py:2256 的 FP8 容器中可有 BF16 与比例字节 | 逐槽核对 dtype、物理跨度、scale、环形边界和邻槽不变，证明真实读者。未知布局拒绝。仅能重置时须清空全部视图并核对新请求 |
| 量化与 MoE | 复用算子前后核验、专家选择和消费账本 | compilation/passes/norm_quant_fusion_pass.py:387、ops/fused_moe/moe_comm_method.py:517、token_dispatcher.py:121。区分动态 MX 量化、MXFP、共享专家附加参数及依容量和组大小分派 | 验证打包半字节和尺度、专家局部分片、路由整数与 combine 行、有效行和 padding，排除仅改变副本 |
| Native、通信 | 复用源码、CPU 桩测试与符号约束 | 以目标镜像的工具链复编。区分调用入口、真实 HCCL 和异步完成。设备分派差异可能改变 collectives | 核实加载库和函数地址、计数、实际缓冲区、在途租约和下一读者。缺 rank、错误 ABI、错误 SHA 均应在写入前拒绝 |

每个设备用例先跑裸服务和空闲对照，固定请求、采样、软件和模型身份。通过角色试验后再做代表项日常循环。清理后所有 rank 审计归零并发送新请求。状态不明时隔离并保留第一份失败，不推算平台级通过率。

## 124 的无设备检查

- [S1 与 postwrite 回执](v0.30.0.post2-a5-a163eeea83b5-s12-r1.json)记录 torch、torch_npu、transformers、vLLM、vLLM-Ascend、插件六项检查。无设备时探测不到驱动设备的提示保留在运行日志中。
- [补充算子与双库回执](cann921-a5-s2.json)记录 9 个真实 schema，包含 sparse_flash_mla 和 sparse_flash_mla_metadata。镜像的 _build_info.py 声明 A5，SHA 与 S0 对齐。算子包首次导入时编译了扩展，连同双库检查共 231.57 秒，其中 Native 检查约 50.93 秒。注册可见不等于真机分支可运行。
- CANN 9.2.1 下 postwrite、HCCL 均已编译，检查 ELF、符号和 dlopen。CPU 桩覆盖了地址、快照与流区域。HCCL 没有发起集合通信。
- [清理回执](v0.30.0.post2-a5-a163eeea83b5-cleanup.json)列出三份 PC 校验包与 SHA。PC 目录为 D:/CodexArchives/framework-images/v0.30.0.post2-a5-a163eeea83b5/。仅清理本次新增镜像和 3 个已退出的临时容器，保留两端取证目录。下载前、下载后、清理后的 /home 分别为 79.06、53.29、78.97 GiB。
