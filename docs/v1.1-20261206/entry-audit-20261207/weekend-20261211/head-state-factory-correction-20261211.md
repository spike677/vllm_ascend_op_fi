# 实际 ModelState 工厂与 head 接线

实际新镜像由 patch_model_state.py 将 runner 的 init_model_state 替换为 init_asecnd_model_state。普通 GLM/V2 使用 AscendModelState；Qwen3.8 混合模型使用 AscendMambaHybridModelState；Qwen4 的 get_model_state_cls 返回 Qwen4ExpModelState。三者均继承已审查的 ModelState.compute_sample_logits。

Qwen 的 ModelState.model 指向外层模型，而 lm_head 位于 language_model。现在分别核对外层对象、内层对象、compute_logits 的绑定函数、实际工厂返回类型及继承的 compute_sample_logits；实例替换、错误工厂、非标准 head、外来状态类和分片变化继续拒绝。GLM/V2 普通路径仍要求自己的模型对象，不采用 Qwen 的外层关系。

共享注册表仅修改 14 个模型/镜像/角色记录（head 与 logits），其他角色值保持一致。去重按证明内容逐值进行，不再用一份 M1 证明重建全部角色。详细对比见 v3-qwen-head-registry-impact.json。

最终产品提交 4d21bef07，完整 CPU 1,055 项、0 失败、4 项依赖镜像检查，最终文件 SHA 与回执一致。v3-qwen-head-cpu.json 的 1,054 项属于发现工厂问题前的中间版本，不能作为最终验证；最终以 v3-head-state-cpu.json 为准。尚未验证新的 NPU 候选，不登记资格。
