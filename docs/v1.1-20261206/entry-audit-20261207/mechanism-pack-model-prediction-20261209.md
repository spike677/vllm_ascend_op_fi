# 机制能力包 × 模型族：离线预测

状态：源码预测，非兼容或开启资格。依据是已存档的 **0.32.0rc1 镜像实际安装源码**，没有下载权重，没有启动 V4.1 或 GLM。镜像、源码归档和逐文件 SHA 见同名 JSON。Qwen4 的现场事实来自 V2 窗口，不能把 Qwen4 开发镜像叫作正式 0.32 镜像。

## 预测矩阵

| 能力包 | Qwen3.8 | Qwen4 | DeepSeek-V4.1-Flash | GLM-5.3-Flash | 需要的现场证据 |
|---|---|---|---|---|---|
| V2 帧、请求行、控制边界 | 已观测两轮确定性、InputBatch 和采样分段 | 已观测；普通基线持续非确定 | 预计复用协议；待真实 runner/方法绑定 | 预计复用协议；待真实 runner/方法绑定 | runner 函数身份、prepare 后请求与状态槽、execute/sample 对应、全部 rank 的排空证明 |
| 模块输出与 MoE 角色 | dense/SwiGLU 角色已有参考 | gated residual、router、fused experts 需审语义 | 路由专家、共享专家、hash 层及融合分支 | MoE、共享专家、mHC、KDA/MLA 层分支 | 返回结构、实际消费者、融合前后边界；不能把 MoE 最终输出称为 SwiGLU 中间值 |
| 投机解码帧与采样 | 本次关闭，未验证 | MTP 未验证 | DSpark 草稿/目标帧、accepted/rejected 行 | MTP、RecoverSSM 的状态验证 | 草稿/验证步、接受长度、拒绝行、cache 回滚和采样消费；普通 V2 行映射不能直接代替 |
| 稀疏注意力与索引 cache | 全注意力/GDN 各自证明 | QSA、压缩 cache、原始环形 cache | QLI、跨层 KV/index 共享、SWA bounded replay | KPool indexer、tail cache、MLA 和 KDA 状态 | 每种 cache 的 owner、布局、有效行、生产/读取、释放或重放围栏 |
| 量化存储与算子 | W8A8 现场可见 | W8A8 线性层和 W4A8 专家分开 | expert_dtype、量化配置与运行时分支共同决定 | 各层量化、scale/packed 布局决定 | 实际 dtype/shape/stride、量化方法、DQ→QMM 或 grouped 生产消费链 |
| 输出端和 TP 通信 | 复用数学，仍需 V2 绑定验证 | 复用数学候选，尚无注入证明 | 词表分片、TP/EP 实际组待证 | 词表分片、TP/EP 实际组待证 | 完整词表位置、gather 后消费、真实进程组及成员 |

“复用协议”指复用接口和审查方法，**不表示某模型已经兼容**。新增模型仍须匹配实际函数、结构、消费和恢复证据。包的接口用语义角色描述；源码路径仅作为证据定位，不作为按模型名称放行的规则。

## 从安装源码得到的具体约束

1. `DeepseekV41Config` 把 `text_config` 与 `vision_config` 展平，并从量化配置读取 `expert_dtype`。`DeepseekV41Topology` 校验 `compress_ratios`、`kv_source_layer_ids`、`index_source_layer_ids`、`engram_layer_ids` 和 candidate source。不能只看层号或模块名就认定本层拥有 cache。
2. `DeepseekV41MoE` 同时处理 hash 层、共享专家融合、router 在 FusedMoE 内执行等分支。选点必须区分模块存在和实际走到；模型名称不决定路径。
3. `make_decoder_replay` 受 `swa_bounded_replay` 控制，并有 DSpark 等条件。SWA 重放、跨层共享和回收需新的专门证据，不能复用“普通 KV 原位恢复”结论。
4. `Glm5NextTextConfig` 来自镜像的 Transformers；安装模型按 `n_routed_experts`、`layer_types`、`index_topk` 等字段选择 MoE/KDA/MLA。源码要求稀疏 indexer 的 `index_kpool_always_select_tail=True`。
5. GLM 的 `use_replayssm` 与投机解码、prefix cache、mamba cache mode、PP/DCP/PCP 条件联动。它不只是一个“索引 cache 包”，还需要递归状态的验证、恢复协议。按上述四包设计时，在稀疏/状态包中单列此子协议。
6. DSpark 和 MTP 的“草稿与目标帧关联”可共用接口，但具体输出、接受/拒绝和状态恢复规则不同，不能直接复用实现判定。这个区别修正了附件中“到了另一个模型直接复用”的过强表述。

## 已读配置与缺失信息

本次读取了安装包的配置类及模型代码消费配置的分支，**未取得两个具体 checkpoint 的完整 config.json**。因此不填写专家数量、层数、压缩比等部署具体值，不声称已经预测某份制品的全部能力。GLM 的 Transformers 配置类已从同一 0.32 镜像补取（无设备、无模型、无网络）；SHA 见 JSON。配置类默认值不代表某个实际 checkpoint 的配置。后续只取配置文本即可，无需权重。

官方发布说明提供了模型族、DSpark/MTP、QLI、RecoverSSM 的交叉核对：[v0.32.0rc1 发布说明](https://github.com/vllm-project/vllm-ascend/releases/tag/v0.32.0rc1)。它不能替代现场配置和实际消费证据。

## .87 后续只读回传

保留启动原参数；回传实际版本/runner、模型配置 SHA、每层量化方法、TP/EP 成员、投机方式、prefix/图模式、上述 cache owner 与释放边界。按能力包生成“已观测 / 未走到 / 缺契约”，由人工审查语义与恢复，再批准实现。黄区配置用于安排优先级，不用于写死系统行为。
