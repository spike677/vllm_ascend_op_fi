# B 阶段 CPU 交付与逐文件清单

本批 CPU 范围完成，等待 V3 单独上卡审批。没有启动 V0，没有打标签、切 LATEST 或授予 L3。N1 w03 已关闭，其失败不作为 B 的测试结果。

## 候选和测试

未发布候选 `b-cpu-r2-20261209`，484 个源码/测试文件：

| 项 | SHA256 |
|---|---|
| source-manifest.json | `9150091d4d64299fe387709d03c5eca45e9d3ca64a9411223c5d820115459121` |
| wheel | `68b1f85413e5df338d84da860884fe93057fc952d45930205f9802fc0d46bee5` |
| input.tar.gz | `0660e4c8f5d412d072595ec0e04ea3544a7b19b69116fad37968a881c198f01f` |

本地完整套件 720 项：716 通过、4 项因缺少 serving 依赖跳过、0 失败/错误，14.797 秒。4 项在固定 Qwen4 镜像中全部补齐，覆盖合计 720 个用例；不是宣称同一环境运行了全部 720 项。镜像核对 163 个安装模块的 SHA，确认没有从源码树导入产品。真实 V2 runner 的四个入口、继承采样方法和装饰器闭包通过生成契约核对。该无设备容器总耗时 53.143 秒。

0.26 的额外真实类导入检查未通过：r1 直接导入 runner 触发 `DeviceOperator` 循环导入；r2 按正式 Worker 模块导入，触发上游原生库 `std::logic_error: basic_string::_S_construct null not valid`，exit 134，48.579 秒。两次首次错误、容器配置和日志均保留。没有修改上游、伪造设备或绕过检查。已从退出容器读取 V1 源文件，SHA 与契约生成原件逐字节一致，但不能把它当成运行时函数对象核对通过；该项列为 V3 设备窗口前置检查。

原件和复核：[CPU 回执](b-cpu-results-20261209.json)、[安装检查及首次失败](b-installed-cpu-review-20261209.json)。服务器目录 `/home/dcat-q38-full-20261201/b-cpu-r2-20261209/`；r1 原件在同级 `b-cpu-r1-20261209/`。容器均无 NPU 设备、无模型挂载、网络为 none，结束后均已退出。Windows 首次沙箱运行因 asyncio 本地 socket 创建被阻塞，栈和原输出另存；完整 CPU 套件随后在已批准的环境中运行，没有修改产品以规避该问题。

## 产品逐文件变化

比较基线为获批设计提交 `659d0fb4`。逐文件前后 SHA 见 [字节复核](b-product-byte-review-20261209.json)。新增文件的数字为总行数；已有文件为新增/删除行数。

| 文件（fault_injection/b3/） | 行数 | 内容 |
|---|---:|---|
| component_interfaces.py | 新增 44 | 九维接口和 SharedControl；FIA、W8A8 dynamic/prepared、ND/NZ 仅元数据登记 |
| component_profile.py | 新增 59 | 逐 site/rank 候选；歧义、缺事实均不授予可用性 |
| runner_adapters.py | 新增 245 | stored/prepared batch 协议；依接口事实及 C37 选取；准备、采样和逻辑行关联 |
| runner_control.py | 新增 178 | 从 Runtime 搬出的唯一共享控制包装 |
| runner_source_contracts.py | 新增 108 | 真实函数、装饰器闭包、继承入口及绑定后代码身份核对 |
| reviewed_runner_contracts.py | 生成 456 | 固定原件经现有 describe_source 生成；不学习任意现场 SHA |
| runtime.py | +8 / −168 | 委托 adapter；控制时核对入口身份；clean 检查 runner 已排空 |
| contract_observer.py | +4 / −0 | 使用已准备 batch 的真实行映射 |
| foundation_binding.py | +22 / −5 | 记录 V2/继承采样源码；分别验证 V1、V2 的合法帧顺序 |
| foundation_protocol.py | +2 / −0 | 报告实际 runner 协议和源码证明 |

分类：runner 适配新增 567、删除 173 行；生成契约 456 行；元数据 103 行。没有按模型名或公开故障名字新增产品分支。实际自动开放多少项尚未测量，当前不能报告开放数量。

155 个原有产品/扩展文件字节不变。`Consumption` 类保持原始字节；Runtime 除 `_pin_control_boundaries`、`_identity_current`、`clean` 三个方法外 AST 不变。attention、KV、storage、quant、generic、primitives、Native、配方和 model_roles 均未改。wheel 无新增 Requires-Dist，也未发现产品 import atk/msprobe。

测试及工具：`test_runner_adapters.py`、`v1_control_reference.py`、`test_components_offline.py`；生成器 `build_runner_contracts.py`；离线 `role_matcher_offline.py`、`component_change_impact.py`；打包安装检查/复核脚本 `check_b_runner_installed.py`、`run_b_cpu_no_device.py`、`audit_b_cpu_delivery.py`、`report_b_cpu_delivery.py`。旧控制体仅保存在测试参考文件，产品没有备用直接包装路径。

## 核对结果与边界

- V1：旧控制体与抽取后控制体，经恒等 adapter 展开后 AST 一致；基线、注入、消费计数、clean、恢复和审计的 CPU 行为一致。
- V2：sample_tokens 入口保存 batch；上游清空 execute_model_state 后仍正确关联。额外 prompt-logprob 调用不当成采样；LM-head 补齐行不进入请求证据。当前若 logits/matmul 故障遇到补齐行，写入前拒绝 `B3_PADDED_LOGITS_MUTATION_UNPROVEN`；没有宣称该情况已支持，R1 不含这两类。
- 空 housekeeping 不增加 collective；缺 rank、单 rank 错行、采样帧错配在固定边界拒绝；正常 rank 本地状态槽可不同，逻辑请求顺序/token 行范围必须一致，各自槽位反向映射必须成立。未排空时 clean 不宣称恢复。
- C37：源签名、函数体、依赖类结构、闭包目标和实际代码变化均有负例；绑定后替换函数代码可检出。固定 Qwen4 镜像实际函数核对通过。0.26 真实类导入限制如上；本批也不宣称额外镜像的 C37 运行时适用性。
- [离线选点](b-role-equivalence-20261209.json)：65 公开名、67 内部配方、双 rank 134 条对照一致，涵盖路径、角色、顺序、几何、dtype、rank 和原拒绝。4 个 Native 名字在原 bootstrap 缺少目标声明，比较的是缺失/拒绝事实，不能声称重新证明了它们的现场几何。未切换 recipes/model_roles。
- [影响工具 F](b-change-impact-20261209.json)：映射到 13 个契约，65 个名字受影响，其中历史可运行集合为 61 个。旧原件仍是历史证据，不能迁移为本候选通过；其余 4 项保持原有阻塞/不适用。V3 的 0.26 补测因此不能只抽查少数项。

## 后续审批

[V3 上卡任务书](b-v3-hardware-approval-20261209.md)单列固定候选、65 项普查、R1 21 项、0.26 受影响集合及停止条件。新 CANN Native 重编和四项实测另列审批，不包含在本批 CPU 完成结论中。
