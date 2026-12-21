# R0 · Qwen4 第 9 行普通 QSA 与同名专家边界

以 `3c43f0182` 的 [四成员修订包](paired-kit-config-dev179.json)为输入，原位复核 [qprod179q](qprod179q-review.json) 和 [qprod179e](qprod179e-review.json) 两份原始 tar 的摘要及逐入口记录。[离线结果](r0-qsa-dev179.json)限定在 dev179。两个历史窗口均为 A2、单 API、双引擎各 TP1、EP2，均已释放。没有新增设备、现场、写入或恢复资格。

## 首个迁移单元

* 公共原语沿用 `service_catalogue.CONTRACTS`、`service_quant_roles.EDGES`、`service_projection.transform_projection` 和 `primitives.activation_quant`。第 9 行 `activation_scale_contraction@2.0.0` 对每个有效行以实际动态正尺度 s、量化前输入 x 和浮点 gain = 1/256 计算 `s' = s × gain`、`q' = clamp(round(x / s'), -128, 127)`，取最近偶数，码为 INT8。保留权重、权重尺度、非目标行及原始输入，测量饱和比例需另有原件。注入能检验缩尺度后重新编码，缺少自然离群来源证明。
* 语义位置在动态量化返回、乘法读取之前。必须同时读到改动的码与缩小后的逐行尺度。普通任务取 `*.self_attn.*`，同一层需闭合主投影和索引投影两个读者。专家任务取 `*.mlp.experts.routed_experts`。两个任务共用 `quant.saturation` 和计算关系，许可、物理写区、读者及恢复回执按任务分开。
* 同一配置下默认 30,760 个逻辑权重键用于统计候选范围。普通 40 键映射至 10 层的 20 个分离模块。专家 30,720 键中 W13 的 20,480 键有可见边界，融合 W2 的 10,240 键缺量化前输入。逻辑键数、实际所在模块数、有效调用、逐槽命中各自计量，不把真实路由稀疏解释为全部键均有实改。

| 历史入口 | 生产和读取 | 改变和恢复 |
|---|---|---|
| 普通 dcat | 两侧各 190、180 份共享输入，分别 380、360 次读取 | 各 20 条路径有改动。状态恢复和记录中的同题回答匹配 |
| 普通蓝区 registry | 两侧各 180 份共享输入，各 360 次读取 | 同上。两入口只见 shared/1、shared/2-254，未覆盖独立生产或融合第四片 |
| 专家 dcat | 每侧 W13 命中 720 次，含后继 W2 的总读取各 1,440 次 | W13 有效改动 114,032、118,928 对，W2 改动为 0。两侧合计 66,693 次远端发给本地空载侧，状态恢复 |
| 专家蓝区 registry | 每侧同为 720 和 1,440 次 | W13 有效改动 114,029、118,931 对，W2 改动为 0。空载侧远端 49,633 次，状态恢复 |

两次专家周期各有 6,025 个层与专家槽组合未路由。蓝区 registry 未执行黄区实际 ELF。读者已消费不等同每个回答均可逐题归因。原件中的 `persistent` 描述服务级持续干预，当前两项采用 `ONLINE_CHECK_REQUIRED`，不改持久权重。

## 部署绑定与现行门禁

以下产品模块除注明外位于 `fault_injection/b3/`，行号按 dev179 对应源码。

| 职责 | 本次核对到的绑定 | R1 的候选边界 |
|---|---|---|
| 模型 | `service_projection_binding.py:90–113,166–191` 通过模型结构和方法记录物理别名与融合切片。`service_qsa_prebound.py:33–91` 要求全部分离层成对出现 | 复用本代清单，保留实际分片、权重格式、存储区隔离和完整读者闭包。不支持独立索引的融合第四片单独标缺口 |
| 框架 | [两栈源码索引](qsa-production-sources.json) 中 Ascend qsa.py:1369–1391 依据门控、实际行数、热点、设备和输入选择父类或共享分支。A2:1714/1725 经 quant_method.apply，A3:1709/1719 经模块调用。W8A8 dynamic:104–144 区分 prepared 和重新量化，最终调用 npu_quant_matmul | 从实调区分入口与共享。非热点行数大于 256 可回退，不能从 SHA、prompt 长度或可复用资格推定。验证 255/256/257 和短解码，A3 模块接受 prepared 的能力待证 |
| 硬件 | `service_qsa_input.py:74–83,100–126` 对照 HardwareProfile、热点方法和量化类型。`service_qsa_production.py:28–99` 在本代绑定 prepare_input_for_overlap 与 apply 中取 npu_dynamic_quant、npu_quant_matmul | 同流验证生产者、主读者、索引实际有效前缀、x1/x2、scale 与 pertoken_scale、返回形状、额外别名读者。算子缺失时拒绝对应任务。这里无自研 Native 调用证明 |
| 拓扑 | `service_qsa_replicas.py:61–82,138–182` 与 `service_qsa_prebound.py:346–376` 核服务成员与各 TP 组列和索引副本。两个 DP 独立调度，有序组内按分片比对 | 实际 TP/DP/EP、组序、同代所有成员和空载保持硬约束。SP、物理补齐、真实组及投影分支仍需现场证据 |

专家对照保留 `service_expert_binding.py:177–231` 的定位、权重和专家映射。已审 AllGather 分支中，`dcatpfi_tools/service_ep_temporary.py:88–142` 在实际派发后构造 `service_routed_inputs.RoutedInput`。`service_expert_packets.RoutedBatch.encode` 按逆排取派发前源行和派发后有效槽，只在这些槽替换码和尺度。与普通投影共用 `service_projection_events.encode → transform_projection → activation_quant`。随后 `service_projection_grouped.ScaleRead` 分别核 `grouped_matmul_swiglu_quant_v2` 的 x/x_scale、`npu_grouped_matmul` 的后继输入，再核返回。不能凭注册对象推断现场实调，AllToAll、MC2 与 FusedMC2 各需独立绑定。专家实现在本切片保持不动。

## 指纹误拒与必须保留的安全结果

1. `dcatpfi_tools/service_dedicated.py:31–46,1005,1031` 及预检的 scheduler_sources 直接或间接检查源码摘要。普通 QSA 还在 `service_qsa_replicas.runner_signature` 将两个 Runner 文件摘要和精确类、dummy_run/is_profile 语义并用。应分别核原生控制排空、回执、恢复和真实 Runner 调用协议，保证只读诊断不受陌生版本指纹单独影响。
2. `service_qsa_input.review_sources` 以 PATHS 的键做准入并逐个核六个依赖。`Readers.describe` 与 `service_qsa_prebound.separate_layers` 又由同一键推定分支。将临时副本各加一行注释，AST 均未变。A2、A3 两份 qsa.py 都报 `QSA_SOURCE_UNREVIEWED`，准备模块报 `QSA_DEPENDENCY_CHANGED`。A3 只替换一个文件，另六份使用同一组 A2 原件。测试对文件守卫提供只有 __file__ 的对象，不执行归档源码，不证明运行兼容。
3. `service_qsa_prebound.Inventory` 将 source、branch 写进 dispatch.readers，`service_admission.location_identity` 再将其纳入 witness。`service_qsa_replicas.verify_sites` 与 `verify_partition` 比较整个 dispatch。四成员夹具只改一人的 source 就报 `QSA_REPLICA_SELECTION`，重算该人的 witness 也不同。专家的 `service_moe.sources`、`service_expert_binding` 和 `service_expert_replica.verify_inputs` 同样检查文件、来源集合及全量 dispatch。应将上游 SHA 留在原件的观察字段，逐项比较真正影响行为的角色、调用、布局和归属，不按新字典/类名列表再次分流。
4. 新授权应签发给通过能力核实的本代实际任务和完整闭包。旧签名、原许可、wheel/RECORD、绑定代际、恢复字节摘要和归档完整性继续原样校验。源码未知只降证据等级并说明待核点。缺读者、能力或全组恢复仍禁写。不要把已有许可去掉字段后复用。

### CPU 回归与 R1 退出判断

[8 项回归](../../../../../tests/product_tools/test_r0_qsa.py)在独立安装 dev179 后通过。使用 CPU 的 Runner、stream、QMM 和小张量，沿用 `test_qsa_replicas` 夹具替代框架发现和 Runner 签名，实际调用安装版数值函数、事件、绑定、组核验与撤销。未签发许可。

* 独立参考向量验证正负饱和、2.5→2 与 3.5→4 的最近偶数、有效双读和补位不动。逆序专家槽单测核回填与重复目的拒绝。两个任务的 dcat、registry 同名而目标不同。普通入口不接受专家范围或缺索引的单读者筛选。
* 克隆激活实参、漏读、非法旁读、等值换权重对象、布局不符、物理别名、缺人、乱序和重复均拒绝。缺 QMM 在 dev179 报 D032_BUSY，已安装的前序 hook 撤销。缺字节确认、残余 owner 或未恢复不得通过空闲检查。
* 旧版仅指纹变化的误拒只作 R0 历史断言。R1 先单独验等价迁移，再另验行为变化。仅注释或确认等价的补丁应允许只读核查，契约实证满足后才可按新许可做同组真实读者验证。缺算子须能给出明确缺项。接口签名未变而阅读对象、共享方式或实际分派改变时不得直接复用。启动绑定不证明实收。回退使用封存旧包和原协议，不给新包沿用历史安装或现场资格。

### 复跑

在内层工作树、已装 dev179 与 CPU Torch 的隔离解释器执行。Windows 本次还为 CPU Torch 指定宿主运行库目录。参数 `--stack` 是已解开的 A2 源文件根目录，`--alternate-qsa` 是备用单文件。输出按 UTF-8 和 LF 与[结果](r0-qsa-dev179.json)比较。

```sh
python -I -B tools/service_validation/r0_qsa.py \
  --kit ../../outputs/blue-review-20261221/qwen4-dev179-config-review.zip \
  --kit-sha256 00f8b639ceb18ed758a44899ae7749b0445eced55e68e24308c9c3c6ad6163bd \
  --windows .codex-tmp --service20 docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20 \
  --stack ../../.codex-tmp/p3-static-src-20261210/qwen4 \
  --alternate-qsa .codex-tmp/vision-stack39/q3/vllm_ascend/models/qwen4_exp/qsa.py
python -I -B -c "import sys,unittest; sys.path.extend(['tests/product_tools','tests/worker_extension','tools/service_validation','.']); unittest.main(module=None,argv=['r0','test_r0_qsa'])"
```
