# V3 r3：目录拒绝修复与开窗前排查

结论：最小修复和 CPU 门禁完成；发现另一处可中断目录的旧采样导入，按负责人要求不开下一设备窗。产品仅改 runtime.py 的导入及逐配方 except 类型；没有修改任何故障数学、配方参数、handler、Consumption、Native 或恢复。

## 候选与验证

- 候选：`b-cpu-r3-20261209`，485 个源码/测试文件；相对 r2 新增一个测试文件、修改一个产品文件，483 个文件字节不变。
- 源码清单 SHA256：`74f641221dcaedd41f4fb2e2e3ce4aef7d48c2d3cbd069e752da5c4d314599df`。
- wheel SHA256：`bddd9e7fe2ec3e43684d6a56dcfa311d8acaf8209d50ee349ae89c6c71d3b5db`。
- 源码/测试包 SHA256：`46e2151aeae13c871f3f94d821af3f5e7bab7b1befb359629d119143a5658ca3`。
- 完整 CPU：733 项，本地 729 通过、4 项 serving 依赖跳过；两套固定镜像各 17/17 通过（13 项新增设备分支测试 + 4 项 serving），补齐这 4 项。未声称在同一镜像跑完全部 733 项。
- 另外 4/4 排查工具测试通过，包括缺少旧 sampler 模块时整个 Runtime 初始化仍会抛 ImportError 的复现。
- 两个检查容器均不挂模型或 NPU，network=none，已退出；未停 ATK。正式复核各约 9.2 秒，不含上传准备。
- [逐文件差异、CPU 和候选身份](v3-r3-guard-audit-review-20261209.json)；[影响报告](v3-r3-change-impact.json)。旧候选、w01 首错和两轮无设备检查原件均保留。

## 新增阻塞：旧 sampling.validate 导入

`Runtime.__init__ → SemanticTargets.resolve(sampler.exponential_noise) → sampling.validate → import vllm_ascend.sample.sampler`。
新镜像中该旧模块不存在。已在独立、无设备、无模型容器中直接导入核实：`ModuleNotFoundError`，异常 `name=vllm_ascend.sample`，原文 `No module named 'vllm_ascend.sample'`；原件与 SHA 已归档。sampling.py:11 在检查 sampler 类型和源码之前就导入；ImportError / ModuleNotFoundError 不在此次获批的 `(ValueError, ContextRefused)` 捕获范围。真实 Runtime CPU 夹具已复现异常逸出。V2 的普通非 MTP 生成路径在 model_runner.sample 中断言 sampler 非空并调用它；此前 w05 已成功完成普通生成，所以不能假设 sampler 不存在来跳过这条分支。
当前 r3 仍保留这一行为，未擅自捕获 ImportError，也未把新采样器当作已适配。建议下一步另行批准后，在旧采样准入处只处理“确实缺少该旧模块”的情况，返回该配方的结构化不可用；不能吞掉模块内部其他依赖导入错误，不能改为默认成功。

## 源码校验与目录预测的边界

源码和 AST 比对能离线确定；实际实例绑定、KV 物理布局、词表分片、真实 TP 组、启动身份与安装 dispatcher 等条件不能由源码文件推出。因此交付完整 65 名称 / 67 内部配方的离线预测与逐项对账，但不是伪造一份真实 Runtime 目录。新镜像有已确认的目录中断，真实目录尚未产生。所有预测 `allowed=false`，不授予资格。

- 0.26：14/15 组通用源码检查通过；未通过的是不存在的 `quant.prepared`，在该环境没有声明 PreparedLinearInput 时不进入此分支。LM-head 三份旧 SHA 全部匹配，V1 runner 源码契约匹配。真实 Worker 的无设备导入限制沿用原记录，仍须上卡核对。
- 新镜像：15 组中仅 `quant.prepared` 源码契约通过，其他 14 组不通过；其中 MLA 是当前 Qwen3.8 未选择的路径。V2 runner、基类和装饰器源码契约均通过；LM-head 三份旧 SHA 均不匹配，按批准保持拒绝。这些是源码审查缺口，不是故障数学失败，不可仅替换 SHA 放行。
- 新镜像的 R1 模块组还涉及 GDN 观测源码，量化组涉及 W8A8 源码；仅修目录异常不等于 R1 可以开启。不能按原“底座一适配就能全开”作保证。
- 第一轮检查工具沿用了新路径去找 0.26 的量化/decoder 文件，造成两处路径误判。已根据 ca63 实际初始化原件改为 `quantization/methods/w8a8_dynamic.py` 与 `vllm/model_executor/models/qwen3_next.py`，在独立检查容器重算；原件保留，没有为通过而寻找任意匹配文件。
- [0.26 安装源码检查](v3-r3-026-source-checks.json)、[新镜像安装源码检查](v3-r3-qwen4-source-checks.json)。

## 设备分支与异常边界

静态扫描范围是 b3 及 src 下 qwen38 provider：112 个含设备条件/源码校验的函数候选、31 个设备比较条件。它们不是 112 个实际执行守卫。逐项清单含条件、位置、显式 raise、捕获类型、可能逸出的异常、调用阶段：[机器清单](runtime-guard-inventory-20261209.json)。历史 provider 不冒充 B3 初始化路径；尚未确定调用方的静态候选显式标记待审。

| 位置 / 函数 | 设备条件 | 边界 |
|---|---|---|
| `fault_injection/b3/attention.py:11` / validate | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/collective_reference.py:16` / reference | `value.device.type == 'cpu'` | static_candidate_requires_caller_review |
| `fault_injection/b3/collective_reference.py:31` / classify | `value.device.type == actual.device.type == 'cpu'` | static_candidate_requires_caller_review |
| `fault_injection/b3/communication.py:13` / actual | `runtime.model_device.type == 'cpu'` | recipe_initialization |
| `fault_injection/b3/environment_runtime.py:90` / evaluate | `runtime.model_device.type == 'npu'` | shared_initialization |
| `fault_injection/b3/environment_runtime.py:125` / evaluate | `runtime.model_device.type != 'npu'` | shared_initialization |
| `fault_injection/b3/kv_cache_identity.py:9` / describe | `tensor.device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/mla_admission.py:25` / validate_recipe | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/mla_rope.py:23` / validate | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/native.py:16` / validate_residual_sources | `runtime.model_device.type == 'cpu'` | recipe_initialization |
| `fault_injection/b3/opaque_consumers.py:29` / validated_reader | `runtime.model_device.type != 'npu'` | shared_optional_probe |
| `fault_injection/b3/parameter_storage_probe.py:14` / layout | `tensor.device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/parameter_storage_probe.py:19` / layout | `tensor.device.type == 'cpu'` | later_binding_or_execution |
| `fault_injection/b3/parameter_storage_probe.py:31` / private_roundtrip | `tensor.device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/prepared_runtime.py:32` / declared_prepared_type | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/quant.py:187` / validate_pairs | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/rope.py:28` / validate | `runtime.model_device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/rope_contracts.py:30` / validate_parent | `runtime.model_device.type != 'cpu'` | later_binding_or_execution |
| `fault_injection/b3/runner_adapters.py:240` / select_adapter | `runtime.model_device.type == 'cpu'` | shared_initialization |
| `fault_injection/b3/runtime.py:319` / __init__ | `self.model_device.type == 'npu'` | shared_initialization |
| `fault_injection/b3/runtime.py:306` / __init__ | `self.model_device.type == 'npu'` | shared_initialization |
| `fault_injection/b3/runtime.py:276` / __init__ | `self.model_device.type != 'cpu'` | shared_initialization |
| `fault_injection/b3/runtime.py:408` / fence | `self.model_device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/runtime.py:498` / _describe | `cache.device.type == 'npu'` | recipe_initialization |
| `fault_injection/b3/runtime.py:641` / _activate_kv | `t.device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/storage.py:141` / __init__ | `tensor.device.type == 'npu'` | later_binding_or_execution |
| `fault_injection/b3/storage.py:175` / __init__ | `tensor.device.type == 'cpu'` | later_binding_or_execution |
| `fault_injection/b3/weights.py:51` / prepare_metadata | `scale.device.type != 'cpu'` | recipe_initialization |
| `fault_injection/b3/weights.py:79` / activate | `weight.device.type != 'cpu'` | later_binding_or_execution |
| `src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/census.py:10` / tensor_format | `tensor.device.type not in ('npu', 'privateuseone')` | legacy_provider_not_called_by_b3_catalogue |
| `src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/physical_storage_witness.py:13` / __init__ | `tensor.device.type != 'npu'` | legacy_provider_not_called_by_b3_catalogue |

初始化中的明确拒绝大多为 ValueError；本次仅新增捕获 ContextRefused。逐项代码中的 ImportError、AttributeError、TypeError、OSError，以及环境初始化、只读 validated_sites 复核、安装阶段再次验证、FoundationProtocol 和 RunnerAdapter 共享初始化的异常仍可中断目录。未把这些统一吞掉；已确认的实际新缺口是上述 sampling 导入，其他动态条件保持未证明。

影响工具 F 已读取这份清单，输出旧守卫 ID 与影响名称。无法精确缩小依赖的历史路径使用保守影响集合，不能推断为“零影响”。

## 65 项离线预测与 A2 对账

0.26 公共准入预测为 65 unknown（没有新实例底座证明）；新镜像公共准入预测为 60 unknown、5 unavailable（视觉）。A2 原来的 B8 配置排除随 max_num_seqs 从 1 改为 8 移除。另有 LM-head 的底层 provider 预测为 unavailable / LM_HEAD_SOURCE_CHANGED，但 contract_runtime.catalogue 在共享底座未证明时会把公共条目的状态和首行原因覆盖为 unknown / FOUNDATION_UNPROVEN；底层原因为单独字段保留在预测表中。这个显示差异已报告，未顺手修改。所有预测仍受整个目录被 sampler 导入阻塞的前提约束。

[0.26 完整预测](v3-r3-026-offline-catalogue.json)；[新镜像完整预测](v3-r3-qwen4-offline-catalogue.json)。

| 名称 | 0.26 公共预测 | 新镜像公共预测 / provider | 新镜像源码缺口 / 已知前提 |
|---|---|---|---|
| activation.bitflip_exponent | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.bitflip_sign | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.inf | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.nan | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.precision | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.random | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.swiglu_precision | unknown | unknown / unknown | gdn.device, gdn.kernel |
| activation.zero | unknown | unknown / unknown | gdn.device, gdn.kernel |
| attention.alias_write_loss | unknown | unknown / unknown | attention.backend, gdn.device, gdn.kernel |
| attention.denominator_proxy | unknown | unknown / unknown | attention.backend, gdn.device, gdn.kernel |
| attention.destination_misdirect | unknown | unknown / unknown | attention.backend, native.decoder, native.norm |
| comm.allreduce_quant.entry | unknown | unknown / unknown | tp.communicator, tp.parallel_state |
| comm.allreduce_quant.native | unknown | unknown / unknown | tp.communicator, tp.parallel_state |
| kv.bitflip_exponent | unknown | unknown / unknown | attention.backend |
| kv.bitflip_sign | unknown | unknown / unknown | attention.backend |
| kv.key_quant.fp8_coarse.head_post | unknown | unknown / unknown | attention.backend |
| kv.key_quant.fp8_coarse.head_pre | unknown | unknown / unknown | attention.backend, rope.attention, rope.kernel |
| kv.key_quant.fp8_coarse.token_post | unknown | unknown / unknown | attention.backend |
| kv.key_quant.fp8_coarse.token_pre | unknown | unknown / unknown | attention.backend, rope.attention, rope.kernel |
| kv.key_quant.int4.head_post | unknown | unknown / unknown | attention.backend |
| kv.key_quant.int4.head_pre | unknown | unknown / unknown | attention.backend, rope.attention, rope.kernel |
| kv.key_quant.int4.token_post | unknown | unknown / unknown | attention.backend |
| kv.key_quant.int4.token_pre | unknown | unknown / unknown | attention.backend, rope.attention, rope.kernel |
| kv.misdirect.cross_block | unknown | unknown / unknown | attention.backend |
| kv.misdirect.in_block | unknown | unknown / unknown | attention.backend |
| kv.nan | unknown | unknown / unknown | attention.backend |
| kv.precision | unknown | unknown / unknown | attention.backend |
| kv.random | unknown | unknown / unknown | attention.backend |
| kv.tail_corruption | unknown | unknown / unknown | attention.backend |
| kv.zero | unknown | unknown / unknown | attention.backend |
| lm_head.accumulation_precision | unknown | unknown / unknown | gdn.device, gdn.kernel |
| lm_head.vocabulary_collapse | unknown | unknown / unavailable | legacy.lm_head |
| logits.inf | unknown | unknown / unknown | 待真实底座与绑定证明 |
| logits.nan | unknown | unknown / unknown | 待真实底座与绑定证明 |
| logits.random | unknown | unknown / unknown | 待真实底座与绑定证明 |
| matmul.accumulation_range | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| mlp.contribution_loss | unknown | unknown / unknown | gdn.device, gdn.kernel |
| norm.output_gain | unknown | unknown / unknown | gdn.device, gdn.kernel |
| norm.variance_over | unknown | unknown / unknown | gdn.device, gdn.kernel |
| norm.variance_under | unknown | unknown / unknown | gdn.device, gdn.kernel |
| projection.input_attenuation | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| projection.input_buffer_swap | unknown | unknown / unknown | native.decoder, native.norm, quant.dynamic |
| projection.nonfinite | unknown | unknown / unknown | gdn.device, gdn.kernel |
| quant.activation_requant | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.batch_scale_crowding | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.requant_path | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.rounding_bias | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.saturation | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.scale_overestimate | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| quant.scale_transfer_corruption | unknown | unknown / unknown | gdn.device, gdn.kernel, quant.dynamic |
| rope.position_clip | unknown | unknown / unknown | gdn.device, gdn.kernel, rope.attention |
| rope.position_row_swap | unknown | unknown / unknown | gdn.device, gdn.kernel, rope.attention |
| sampling.noise_bias | unknown | unknown / unknown | sampling.exponential |
| vision.compute_precision | unknown | unavailable / unavailable | MODEL_VISUAL_CONV_ABSENT |
| vision.input_quant | unknown | unavailable / unavailable | MODEL_VISUAL_CONV_ABSENT |
| vision.operand_quant | unknown | unavailable / unavailable | MODEL_VISUAL_CONV_ABSENT |
| vision.output_gain | unknown | unavailable / unavailable | gdn.device, gdn.kernel, MODEL_VISUAL_CONV_ABSENT |
| vision.spatial_padding | unknown | unavailable / unavailable | MODEL_VISUAL_CONV_ABSENT |
| weight.bitflip_sign | unknown | unknown / unknown | 待真实底座与绑定证明 |
| weight.precision | unknown | unknown / unknown | 待真实底座与绑定证明 |
| weight.random | unknown | unknown / unknown | 待真实底座与绑定证明 |
| weight.requant_bias | unknown | unknown / unknown | 待真实底座与绑定证明 |
| weight.scale_corruption | unknown | unknown / unknown | quant.dynamic |
| weight.sign_corruption | unknown | unknown / unknown | 待真实底座与绑定证明 |
| weight.zero | unknown | unknown / unknown | 待真实底座与绑定证明 |

## 下一步

等待负责人处理新增 sampling 导入缺口与其他源码契约缺口的范围；本次不顺手修改、不启动新窗。V0 仍合并在 V3 第 3 步，ATK 历史追查仍暂缓；无标签、无 LATEST、无 L3。
