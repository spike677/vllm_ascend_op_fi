# V2-Lite 夜间普查后的执行边界

模型目录 /home/haoran/models/DeepSeek-V2-Lite-W8A8 已按负责人授权只读检查，未写入任何文件。config.json SHA256 为 229913ea2a346ccdb571bb3cb23414ca3a0ee1a9455fe88a15a5788bc837cb75；架构 DeepseekV2ForCausalLM，27 层、hidden_size 2048、64 路由专家、2 共享专家，kv_lora_rank 512，q_lora_rank 为 null。量化描述及索引存在；config 中 quantization_config=null 不等于没有量化，以实际加载后的类型和量化描述为准。

本次先跑完整49项只读普查。它对照Qwen冻结技术审查的具体目标、签名和源码SHA，结果可能因模型结构不同显示需要适配。这个结论不能直接解释成机制在DeepSeek上不支持，也不能用历史实测绕过缺失字段。

已有产品源码明确包含 DeepSeek V2 的连续路径：continuous_model.py 校验实际模型/runner、同步eager、无多模态/推测解码，以及固定安装源码SHA；continuous_binding.py 只放行 18.api_half、22.wrong_row、39.output_proxy、28.fia.denominator_replay、8.restore_offset。其中前三项属于本轮49项优先对照；49项中的 28.fia.query_partition_proxy 不是旧 MLA denominator_replay，不能互换登记；39.matmul_range 当前不在该 DeepSeek 名单，不能由39op推导可用。

后续依据实际普查结果逐项决定：
- 18：实际 AscendRMSNorm/GemmaNorm 类型及 norm 源码SHA；融合Q/K站点有实际父对象才存在，不能沿用Qwen路径。
- 22：实际 AscendMLAImpl、MLA/rotary源码SHA、use_mla_rope、fa_quant_layer、speculative_config、两个preprocess方法无实例包装；后续单循环仍须证明真实Q/K消费者及恢复。
- 39op：实际受支持量化投影、量化方法和算子调用边界；缺这些证据时先补只读或CPU适配，不装许可试探。
- 视觉及Qwen固定层/参数路径：缺目标时明确不适用当前模型或需要模型选点适配，不能按层数拼接新目标。
- EP关闭，TP2；不扩大到V4或MC2。只读完成后，仅技术适用证据齐全的项进入开发单循环；使用验收许可也不生成正式登记。

开发单循环保持基线 → enable → 真实HTTP故障请求 → disable → OFF/health → 审计清零，原件按rank/owner关联。未通过保留首次错误，不能放宽校验。模型目录只读挂载，输出全部写本任务窗口目录。此文是准备说明，不是实测通过记录；当前夜间顺序仍是范围冒烟、Qwen只读、V2只读，然后才执行开发单循环。

## 静态目标相同不等于产品接线已适配

冻结技术审查对 row24 只检查 runner.sampler.forward，对 row38_entry 只检查 tensor_model_parallel_all_reduce；这两处函数可能在 V2-Lite 上与 Qwen 完全相同。因此只读输出中的 DIRECTLY_APPLICABLE 只表示该项已列出的静态函数、签名、源码与 ABI 检查通过，不能用它跳过模型接线门禁。

开发单循环前另外核对实际模型类与 continuous_binding.py 的模型路由：现有 DeepSeek V2 连续路径仅允许 18.api_half、22.wrong_row、39.output_proxy、28.fia.denominator_replay、8.restore_offset，其他项会被 MLA_CONTINUOUS_SITE_NOT_ADAPTED 拒绝。本轮49项交集只有前三项。row24、row38即使静态函数审查通过，仍记“产品模型路由需要适配”，不装许可强行尝试，也不把它们当作已获资格。

反向也成立：18/22/39op 在 Qwen 固定模块路径上的检查失败，不意味着已有 DeepSeek 实现失效。须根据本次实际 census 明确对应的真实模块、类型和源码，再形成单独的开发适配记录；不得把 Qwen 的目标路径替换后继续沿用原登记 SHA。最终普查汇总要分别列静态技术检查、模型语义选点、产品路由三个维度。
