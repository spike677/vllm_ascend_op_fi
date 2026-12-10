# 已安装框架事实读取规则：首轮源码核对

执行依据已统一为 `docs/PLAN-v1.md`。静态源码确定适配规则，实例提供对象和值；已审查源码中的属性用途可作正式绑定依据。去重按语义事件，连续 decode 复用存储时仍逐步注入。验证保留对象、阶段、消费者、范围、次数、持续时间和恢复。

状态：已核对以下接口源码，实例绑定层尚未实现；P3 双镜像实机继续。逐文件 SHA、实际函数签名和行号见同目录 `p3-framework-facts-source-review-20261210.json`。来源是两个固定镜像内的安装目录，不是网上同名版本。

| 事实 / 边界 | 原镜像 026 | 新镜像 qwen4（控制器 profile 名） | 使用规则 |
|---|---|---|---|
| 当前 attention 上下文 | `attention.py:get_attention_context` 731 | 同函数 753 | 从本步 forward context 取得当前层、metadata、绑定 cache、该层 slot mapping；不重建映射。metadata 可能为 None，必须记录阶段。 |
| 后端汇总 | 未发现 `collect_layer_backends`；有 `format_model_inspection` 134 | `collect_layer_backends` 220、`format_model_inspection` 137 | 新版汇总按 attention 基类、实际 quant_method/scheme 读取。旧版直接读取实际层和方法对象；不能把格式化模型树当成选点事实。 |
| 普通 Ascend KV 写入 | `attention_v1.py:do_kv_cache_update` 1531、`reshape_and_cache` 1553 | 同名入口 1281、1304 | 使用真正调用的那个入口和实参；cache 是已绑定视图。共享 cache 读取层可能跳过写入；同一事件不在两个入口重复修改。 |
| GDN 递归状态 | `ops/gdn.py:_forward_core` 149 | `attention/gdn.py:_forward_core` 718 | 使用 spec/non-spec state indices 及 prefill_state_indices。新版本还有归一化、gather/scatter 分支；绝不使用分页 slot_mapping 代替。 |
| QSA | 原实例没有 QSA 证据，不按模型简称推断 | `models/qwen4_exp/qsa.py:do_kv_cache_update` 840 | 额外 `source_row_map` 是真实参数，存在时不能省略。QSA 的压缩 cache 组件需单独适配，不宣称普通 KV 适配已覆盖。 |
| Norm 普通/Add+Norm | `ops/layernorm.py:forward_oot` 63 | 同文件入口 88 等 | 根据实际类、活动 forward 函数和 residual 参数判断；普通返回 tensor，融合分支返回 tuple。另有编译融合路径，必须按实际边界选一个。 |
| 权重后处理 | `model_loader/utils.py:process_weights_after_loading` 101 | 同函数 148 | 量化方法可重打包/替换参数；绑定只能在权重后处理和平台补丁完成之后，图捕获之前。新版本还会更新参数 TP 状态。 |

原实例已观察到 64 层中的 48 GDN 和 16 普通全注意力层；QSA 源码存在不等于当前实例使用它。新模型的已加载架构、实现类和实际选择结果仍要逐项记录。

补充源码规则（逐函数行号、签名和 SHA 见 `p3-framework-component-sources-20261210.json`）：

| 组件 | 原镜像 026 | 新镜像 qwen4 | 绑定/执行时读取 |
|---|---|---|---|
| W8A8 dynamic Linear | `methods/w8a8_dynamic.py:apply` 74，后处理 126；可能拆为 weight_1/2 与独立 scale | `methods/w8a8/w8a8_dynamic.py:apply` 114，后处理 146；支持 `PreparedLinearInput` | 实际 quant_method/scheme、后处理参数及存储格式；prepared 时直接使用 quantized/scale/output_dtype，不重复量化共享输入。 |
| W4A8 Linear | `methods/w4a8.py:apply` 183 使用 weight_quant_batchmatmul 和 second scale | `methods/w4a8/w4a8.py:apply` 678 使用单组 grouped_matmul；后处理打包 INT32、scale 的 FP32 位存入 INT64 | 同名方案跨镜像并非同一表示。读取实际方法与参数用途后选组件；不能把 INT64 scale 当普通数值乘法。新实现会 clone 共享 prepared INT8 输入，因为 CANN 会改写输入。 |
| 通信组 | `get_tp_group` 1368、`get_ep_group` 1400、Ascend `get_mc2_group` 141 | 1613、1710、249 | 读取实际 GroupCoordinator 的 ranks、rank_in_group、world_size、device_group/communicator；不从 TP 数字猜 EP 成员。可见接口不是实例组存在证明。 |
| V1 采样 | Ascend `sample/sampler.py:random_sample` 20：指数噪声、除法与 argmax | 依活动 sampler 判断，不能按镜像名字套用 V1 | 读取实际绑定 callable 与 sampler 对象；保留 RNG、请求 seed 和操作数关系。 |
| V2 采样 | 是否活动由实际实例决定 | `triton_kernel_overrides.py` 把 `gumbel_sample` 替换为 Ascend `categorical_sample`；不是仅凭函数名认定的 Gumbel 实现 | 在平台补丁后记录函数对象、模块/源码、seed、pos、expanded_idx_mapping 和 temperature。categorical 与指数噪声是不同组件，不能把行 24 的指数噪声故障直接标成原机理覆盖。 |

实例绑定分两步完成：权重后处理、平台补丁后先绑定模块/参数/活动 callable；cache 分配并绑定后补全实际 cache 视图，二者均在图捕获前完成。每步只读当前 metadata；尚未分配的 cache 明确记为 pending，不从 shape 构造替代映射。

下一步实现实例绑定层与组件统一适配，并核对真正活动的融合入口。按“角色映射 / 组件适配 / 无新增代码”登记两个模型的差异。现有失败原件不被源码存在性审查覆盖，也不据此授予资格。
