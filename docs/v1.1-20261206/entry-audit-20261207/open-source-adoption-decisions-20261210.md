# 三处开源借鉴决定（2026-12-10）

范围：负责人附件 fe725824-5161-4b1d-a238-a8346923f6c5。只读下列三组实现；vLLM-Ascend 文档属于 msProbe 接入参考。不安装这些依赖，不占 NPU，不修改正在运行的 daily-r1 候选。

## 固定源码

| 仓库 | commit | 文件 | Git blob SHA |
|---|---|---|---|
| Ascend/msprobe | `285e00c6d43d5b831c33e14c5a5134af0c43c44d` | [python/msprobe/pytorch/dump/api_dump/api_register.py](https://github.com/Ascend/msprobe/blob/285e00c6d43d5b831c33e14c5a5134af0c43c44d/python/msprobe/pytorch/dump/api_dump/api_register.py) | `37dd41bfc885335c4ef8119d05fe7838282d902b` |
| Ascend/msprobe | `285e00c6d43d5b831c33e14c5a5134af0c43c44d` | [python/msprobe/pytorch/dump/api_dump/pt_hook_manager.py](https://github.com/Ascend/msprobe/blob/285e00c6d43d5b831c33e14c5a5134af0c43c44d/python/msprobe/pytorch/dump/api_dump/pt_hook_manager.py) | `22bcf7e32fbe21e4d49154df7b6440762dff8ad3` |
| Ascend/msprobe | `285e00c6d43d5b831c33e14c5a5134af0c43c44d` | [python/msprobe/pytorch/dump/api_dump/support_wrap_ops.yaml](https://github.com/Ascend/msprobe/blob/285e00c6d43d5b831c33e14c5a5134af0c43c44d/python/msprobe/pytorch/dump/api_dump/support_wrap_ops.yaml) | `bdebbdd33c953eb28d2c65a985b62d815fdbe7e4` |
| Ascend/msprobe | `285e00c6d43d5b831c33e14c5a5134af0c43c44d` | [python/msprobe/core/dump/api_dump/api_registry.py](https://github.com/Ascend/msprobe/blob/285e00c6d43d5b831c33e14c5a5134af0c43c44d/python/msprobe/core/dump/api_dump/api_registry.py) | `ed29195afe19ee598a4eebd47010c3aa55f39750` |
| ndif-team/nnsight | `362198085a8d51db4dec4766b0f76ceae3499170` | [src/nnsight/modeling/vllm/batching.py](https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/src/nnsight/modeling/vllm/batching.py) | `3e6db8dc90ef1851e591d2be79fd96da8092ecc7` |
| ndif-team/nnsight | `362198085a8d51db4dec4766b0f76ceae3499170` | [docs/models/vllm.md](https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/docs/models/vllm.md) | `28cabf9d07794c8747de7f72ac57e445bea25dc4` |
| ndif-team/nnsight | `362198085a8d51db4dec4766b0f76ceae3499170` | [docs/models/vllm-parallelism.md](https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/docs/models/vllm-parallelism.md) | `1737411d71247ef96d9385991eb845e537ccc951` |
| ndif-team/nnsight | `362198085a8d51db4dec4766b0f76ceae3499170` | [src/nnsight/modeling/vllm/fragments.py](https://github.com/ndif-team/nnsight/blob/362198085a8d51db4dec4766b0f76ceae3499170/src/nnsight/modeling/vllm/fragments.py) | `cd7b7191c7f42248ce35a30f54f533e3cf6409bd` |
| Ascend/msmodelslim | `f127d5f79238299a553c6a91e099b80401821528` | [msmodelslim/model/interface_hub.py](https://github.com/Ascend/msmodelslim/blob/f127d5f79238299a553c6a91e099b80401821528/msmodelslim/model/interface_hub.py) | `1f9eb496d34019e57e78da0f35e47e0b0538aa1e` |
| vllm-project/vllm-ascend | `61993b9e4758f70d573d7171319c87899ee133b7` | [docs/source/developer_guide/performance_and_debug/msprobe_guide.md](https://github.com/vllm-project/vllm-ascend/blob/61993b9e4758f70d573d7171319c87899ee133b7/docs/source/developer_guide/performance_and_debug/msprobe_guide.md) | `8c2b15341e491500466bb8f671623737c9622d34` |

机器清单见 [open-source-adoption-sources-20261210.json](open-source-adoption-sources-20261210.json)。Git blob SHA 用于定位源码，不冒充下载包的 SHA256。

## 借鉴决定表

| 借鉴点及已核对事实 | 本项目对应文件 | 决定与原因 |
|---|---|---|
| msProbe api_registry.set_api_attr / register_custom_api 通过替换 Python 属性安装包装；api_register 区分 torch_npu 和 torch.ops.npu；YAML 枚举支持的 API | docs/unified_model_injection.md:92；fault_injection/fia.py；P3 只读观察工具 | 采纳动态解析公开 API、按作用域安装/撤下包装。复用已有做法，不整体引入采集器。包装安装之前缓存的函数引用不会自动重定向。 |
| pt_hook_manager 分开管理 API 和 module hook，采集器自身避免递归观测 | experiments/v11_20261206/test_p3_opaque_observation.py；后续三通道观察器 | 采纳通道及父调用标识、原调用只执行一次、失败原样传播、撤销时核对所有权。观察器只记录有界元数据，不在正常请求里复制大张量。 |
| 官方 msprobe guide 提供 module/API/mix 采集入口，并区分图模式的额外配置 | Qwen4 只读窗口配置 | 采纳按实际执行模式声明覆盖范围；不将文档中的图采集设置直接搬入服务，不把采集安装成功视为消费证明。 |
| NNsight batching 每步重建请求 token 范围；原生 vLLM 与 Transformers 后端的行轴不同；单请求也可能与其他客户端混批 | fault_injection/b3/runner_adapters.py 的 prepared_rows / logits_rows；Runtime 帧关联 | 采纳逐步映射、真实有效行、请求身份检查。继续使用本项目的 rank/帧门禁，不按输入顺序或本地 slot 号猜全局请求行。 |
| NNsight fragments 根据实际分片和融合 QKV/merged projection 处理 gather/scatter；gather 不按每个请求重复调用 | runner_adapters.py；Topology/SharedControl 接口 | 采纳 TP 形态核对清单；不引入它的自动 gather/writeback。自动聚合会改变本项目的 rank 局部故障范围、collective 次数或恢复义务。 |
| NNsight 文档区分 eager 与声明 taps 的执行方式，融合算子内部不能仅靠模块路径访问；保留 view 可能被后续写入覆盖 | Runner 能力报告；组件绑定及证据记录 | 采纳按入口、执行模式、实际调用事实报告可达性。不给 eager、图模式、投机解码统一 PASS；本项目仍独立保证张量生命周期及恢复。 |
| msModelSlim interface_hub 组合不同机制的能力接口，由适配器实现所需部分 | fault_injection/b3/component_interfaces.py、component_profile.py、quant_component.py | 采纳接口分工与按项能力描述。W8A8 第一次实接已经走候选选择、调用、消费、clean；其余 metadata_only 声明不冒充已接线。 |
| msModelSlim 的校准、离线模型转换与存储流程 | q1-w4a8-format-proposal.md；Storage/AttentionCache | 不迁入在线故障恢复。W4A8 格式继续沿用 Q1 的 packing、scale、真实消费者和恢复方案，不重新设计格式，也不拿离线量化成功当在线安全证明。 |

## Python 包装能否看到不透明算子内部

可以补充覆盖，但条件明确：内部确实运行 Python，并在调用时读取被包装的 torch_npu 属性。TorchDispatchMode 在处理外层自定义算子时通常不会再次观测其内部 dispatch；Python 属性包装仍可能执行。已有 CPU 不透明算子用例证明外层 dispatch 与直接 apply 的 module hook 缺口；三通道补充测试单列，不冒充 QSA 的现场证明。

下列情况仍可能看不到：提前缓存旧函数、从其他命名空间引用、直接进入 C++/融合 kernel、图重放不再执行 Python。module hook 只覆盖 Module.__call__ 路径，直接 quant_method.apply 或 module.forward 不自动触发它。未看到不能推导未执行。

Qwen4 只读窗口同时观测 ascend_qsa_shared_dynamic_quant 与 moe_forward_shared 的外层 dispatch、其实际 Python API 调用及模块边界。每条记录包含 channel、rank、frame、site、父调用、序号、输入输出 dtype/shape/stride/storage identity；缺失字段明确 unknown。记录完成及溢出状态，不能用截断日志证明零调用。原语、handler 和消费/恢复标准不因观察通道变化而放宽。

## NNsight limits 的版本与归因

补读了 [公开 limits 页面](https://nnsight.net/vllm/limits/)（2026-12-10）。页面没有提供可核验的对应 commit，因此不把它冒充上述固定源码：页面列出投机解码和部分并行配置限制，也提醒错误行数、跨请求 skip 和失效 view 的风险。固定 commit 的 batching、fragments 与 vllm.md 才是本次源码结论的版本依据。

**更正引用范围：**本次读到的 limits 页面及固定 vllm.md 没有明确给出“prefix cache 命中使目标前向不执行”的条款；不能把这句话记作已由 NNsight 证实。它保留为本项目的执行模式检查项：以 scheduler 实际 scheduled/computed token、cache hit、真实入口调用记录判断。cache 配置开启不等于本次命中，也不等于全部入口不可达。

## 方案落实与验收

详细字段、顺序及 A–D 标准写入 [P3 前提](p3-qwen4-prerequisites-20261210.md)。本表完成的是源码核对和方案修订，不宣称 P3 结构匹配、Runner 能力报告或 Qwen4 三通道实测已完成。

本次换了参考和方案；daily-r1 wheel、故障数学及 Native 未变。复用现有 Runtime/Consumption、组件接口、Fault20/unified 动态 API 解析和 Q1 格式设计。尚不支持的范围继续按实际证据列明；不授予 L3、不切 LATEST。

## 补充 CPU 对照

三通道覆盖对照共 6 项通过，回执 [p3-three-channel-cpu-20261210.json](p3-three-channel-cpu-20261210.json)：不透明算子内的动态 Python API 包装可见，外层 dispatch 只记录外层，直接 apply 不触发 module hook；旧函数引用绕过新包装；原异常保留、算子不重放、撤销后函数身份恢复，输出和 RNG 不变。这是 CPU 反例与正例，不是 QSA/NPU 的现场证据。
