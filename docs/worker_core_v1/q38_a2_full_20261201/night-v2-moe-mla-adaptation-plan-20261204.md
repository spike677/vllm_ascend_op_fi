# V2-Lite 的 MoE/MLA 后续适配边界（未发布）

组合为 A2、0.26、CANN 9.1.0、DeepSeek-V2-Lite-W8A8、TP2、EP 关闭。依据第25窗口只读原件，以及从已关闭的第27窗口容器取得并核对 SHA 的实际模型源码；不是按配置层数猜测模块。原件与逐 rank 路径见 night-v2-moe-mla-role-review-20261204.json。

## 已观察到的角色

两个 rank 的路径完全一致：27个 DeepseekV2MLAAttention 父层、27个 AscendMLAImpl 站点；26个 DeepseekV2MoE 父层、26个 AscendGateLinear 和26个 AscendMoERunner；27个 DeepseekV2MLP 中，26个属于共享专家，只有1个普通MLP。不能把27个MLP当作27个普通稠密层。

模型源码 SHA 为 f22d4458a604875fbc3fb194119519734b3f2b2460276ef2091419ed6988f1be。此源码中的 DeepseekV2MoE.forward 在 `experts.is_internal_router` 为真时直接把 hidden_states 交给专家；另一分支才调用 gate 得到 router_logits。`is_sequence_parallel` 决定是否分块以及之后 all_gather、裁去填充行。这是源码分支分析，当前只读数据没有这两个实例开关的值，不能认定某一分支已执行。EP关闭也不能替代序列并行开关或实际组成员的证据。

MLA父层把 q/kv 投影、norm、rotary、o_proj 等交给 MultiHeadLatentAttentionWrapper。实际 q_lora_rank 为 null 的路线不能套用另一条 fused_qkv_a_proj 路线。MLA算子上的 W_UV、W_UK_T 是已观察到的派生参数；持久权重适配必须考虑这些副本，不能只恢复一个原始投影权重就宣称全部恢复。

## 后续顺序和停止边界

1. 保留18.api_half、22.wrong_row、39.output_proxy的开发单循环证据，不重复授权到其他变体。22已验证的MLA rotary消费链不是Qwen全注意力KV链，不能据此开放14、15、28、40、41。
2. 若推进MoE选点，先补实际 `is_sequence_parallel`、`experts.is_internal_router`、TP/EP组成员及每步有效行/填充行。只读取属性，不触发方法或读权重值；未知保留未观测。
3. 对router扰动，必须证明实际gate生产的浮点分数被选择器消费，并能关联到dispatch；内部router路线没有这条可见边界时另做源码审查。不能以“存在gate模块”替代真实执行证据。
4. 对恢复索引/批内共享类，必须有同一步同一层的输入、分组、combine输出到请求行的关联，以及后续消费者。重复型、切分型和padding的边界分别证明；不能仅改Qwen路径前缀。此夜49项普查没有给公共8新增资格。
5. 持久权重先枚举原张量、scale、预打包和MLA派生副本及真实读取路径；KV先确定压缩cache布局、请求/页面代际和恢复点。证明不足不试探性注入。
6. row24和row38两变体的静态函数与Qwen技术模板相同，但V2产品路由未适配。它们仍保持关闭；“源码相同”不等于组语义或模型入口已验证。

所有后续改动只在开发线候选推进，先CPU、无设备，再独立有界实机窗口。当前没有新增许可、登记或路由；冻结P5-B.1、黄区套件和截图版本不变。新的模型/组组合仍需独立效果、恢复、负例和登记，不能从V2开发结果外推V4/MC2。


## R18现场补证更新

第30窗口两rank各26个MoE父层的is_sequence_parallel均为false；runner存储_gate对应实际model.layers.N.mlp.gate，其weight_fp32均未发现。is_internal_router是property，本工具未执行getter，只记录其源码SHA。TP组成员均为[0,1]，rank_in_group分别0/1；虽然全局_EP也存在，enable_expert_parallel=false且MoE的ep_group未配置。不能把全局组存在当成EP启用。top_k=6、use_grouped_topk=true、topk_group=1、num_expert_group=1、renormalize=false、scoring_func=softmax来自实例普通属性。

这些补齐初始化后的分支输入与组事实；仍缺真实请求中的gate/内部router执行观测、选择/dispatch/combine逐步行归属。没有新增路由、许可、注入或资格。详细原件审查见night-v2-moe-runtime-review-20261204.json。
