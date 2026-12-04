# r2 最终包影响补充

原 `impact-review.json` 的字节保持不变，仍作为候选登记迁移的审查引用。本补充解释最终可选测量包的差异，不改变登记键或技术准入。

三个产品 wheel 来自 `8d8a378b81395a0d82e7151fc2a1cfe0f90be634`；可选测量 wheel 来自 `78cc352de54c1276678532fc87b356e87c9ea088` 的 `optional_effect` 子树。两种源码身份分别记录，不将后者伪写成产品 wheel 的构建提交。

| 路径 | 影响和验证边界 |
|---|---|
| `dcatpfi_tools/service_index.py`、`registry.py`、`sessions.py` | 所有 dcat 产品命令从固定可信索引寻址，保留实际能力与登记检查；多服务、陈旧代际、socket 替换和元数据漂移拒绝。 |
| `dcatpfi_tools/serving*.py`、`reference_host/`、`measurement_archive.py` | 安装后的宿主、证据落盘及 HTTP 文本显示。打包后的参考宿主核心与原实现字节核对，不依赖 experiments 或 build-tools 导入。 |
| `deployment_extension.py`、`deployment_startup.py`、`deployment_capture.py`、包入口和 console script | 固定 Worker 类、本地可信初始化与真实 census；管理 RPC 不创建 authority，部署方鉴权回调保留。 |
| 可选包 `host.py` | 视觉请求用两个 rank 实际图像身份做观测关联，纯文本路径不变；最终修正不再请求未使用的 API logprobs，避免非有限值 JSON 序列化失败。完整 Worker logits、teacher forcing 和原四题算法不变。 |
| 可选包 `cli.py` | 固定索引寻址和七项纯文本摘要，JSON 原件仍保留；无法定义的 NLL/PPL 不从有限子集补造。 |
| `merge_cfe.py`、`dcat_compat.py` | 无关旧重复项保留并告警，新增及目标冲突仍拒绝。模拟器在 wheel 内，导致 wheel SHA 改变；黄区 ELF 不执行该模拟器。 |
| 视觉技术模板 | 仅九个视觉预期绑定来自真实视觉实例，核对 `forward_oot` 函数对象；其余记录保持原身份。 |

机制实现和三个 Native ELF 保持不变，逐文件证明见 `shared-byte-comparison.json`。最终验收必须使用同一个可选 wheel，复跑 7/14/18 精确对照及九个视觉变体，再取得 B8、8K、通信三个独立窗口的原件。根据负责人新的发布顺序，其余文本项留待手动截图时实跑，不能宣称 31 行均通过。CPU 通过与旧版开发实测不能替代最终同包实机证明。

现场升级重新执行 `host_setup.sh`；保留自己的 dcat ELF，重点做 T1/T2 的旧重复 CFE 列表及按名调用。已有 r1 同名条目先按已知备份回滚自有追加部分，不能覆盖或删除无关条目。截图服务仍需负责人在最终冻结后确认启动。

B8 修复前特殊窗口在 attach 阶段被拒绝：当时 `serving_start.py` 捕获单份金丝雀 token，`qwen38/bootstrap.py` 配为 `[tokens]`；Batch 的既有绑定要求 2–8 份 prompt，因此两 rank 返回 `CONTINUOUS_BOUNDED_TOKEN_PROMPTS_REQUIRED`。失败原件完整保留。负责人随后批准两处 B8 接线修复：宿主捕获并传递八份真实金丝雀 token，bootstrap 保留完整组；金丝雀串行 B1，业务八题一次提交，Worker 门禁不变。CPU 共 817 项，0 失败/错误，2 个既有平台跳过，无设备安装核对 494 文件。最终产品身份下重测 B8、7/14/18/40、视觉九项、8K 和通信；实机结论由最终回执提供。

最终同包原件复审已完成：B8、8K、通信三窗口及7/14/18/40、视觉九项全部通过。最终16个变体用例对应31行典型清单中的10行，另外21行仍待负责人手动实跑。精确来源见 final-evidence-index.json；视觉归档 SHA256 为 96315a92bff159b8b56052a0ff8532b9ce014b3b3e19e9e133a6ab1372334e1e。所有窗口均已关闭并撤销隔离。
