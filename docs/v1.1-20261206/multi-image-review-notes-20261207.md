# M批次核对细则与第二镜像依据

2026-12-07；状态：实施前审阅。关联 [一页计划](multi-image-plan-20261207.md)。

## 两处源码事实更正

1. `public030/stack-entry-review.md` 的 AST 报告只证明 `AscendRMSNorm.forward_oot` 函数体中移除了直接 `torch_npu.npu_add_rms_norm` 调用，不能仅据此断言整条 norm 路径不再执行该算子。M4需要沿辅助函数、实际绑定和运行分支追踪到消费点；sampling等签名相同也不足以直接判定语义兼容。M1使用自动化的逐能力契约，不采用“文件SHA不同即整体拒绝”，也不采用“签名一样即整体放行”。
2. `experiments/v11_20261206/native030_build.py` 已同时编译 `libdcat_postwrite.so` 和 `libb3_hccl_quant.so`；`native030/build.json` 已记录无设备检查。M5补的是可复用构建入口、环境组合清单、依赖/ABI及包校验，保留已有工具，不重新声称首次实现HCCL构建。

进一步核对固定0.30原文：`vllm_ascend/ops/layernorm.py`（SHA256 `1770057c3cd170a7433910fc02db2a36bf0443eb218215a243db31761b95e4a6`）的 `AscendRMSNorm.forward_oot` 在有residual时改为调用 `torch.ops._C_ascend.npu_add_rms_norm_bias`，没有residual时仍调用 `torch_npu.npu_rms_norm`。这不是“norm计算消失”。不同故障依赖不同位置，不能把输出hook与指定底层算子拦截一并判为失效；M4应逐能力核对新算子及其消费边界。

## M1及M2边界

- `validated`：当前组合和能力有可验证的实测记录；不自动授予L3。`available_unvalidated`：该能力的静态/运行结构契约完整通过，当前组合尚未实测；方案建议默认允许受M2约束的开启。`unavailable`：明确违反契约，给具体原因。`unknown`：必要信息无法取得、动态分支未覆盖或绑定来源不明；拒绝开启并列缺件。
- 探测绑定实际对象及代码来源、参数/返回布局、调用闭包、dtype/layout、rank组和目标角色，逐名汇总各rank。保留全部身份SHA用于归因和缓存失效；没有人工添加新SHA的常规前置步骤。不可解析的调用闭包不能当作通过。
- 65公开名中的4个Native依赖名：`projection.input_buffer_swap`、`attention.destination_misdirect`、`kv.tail_corruption`、`comm.allreduce_quant.native`；其余61项列Python层状态。Python层仍可调用框架NPU算子，“Python层”不代表无硬件依赖。合并的视觉公开名保留各内部配方明细。
- `dcatpfi_tools/b3_control.py` 现有enable只安装，不运行模型。因此新inject成功门槛若必须含真实消费，需在返回前执行验证请求，不能把刚安装时的零计数直接视为故障，也不能借用上一owner计数。
- 提议启动配置绑定验证请求manifest、profile和超时；使用同次请求ID、owner/代际、rank与目标位置的计数增量。检查所有应命中的目标和合法非目标rank归属；只读/未命中不得伪装消费。按配置用4/8 token或实际所需B8、长输入、视觉输入；不使用与所选点无关的一条通用prompt覆盖全部项。
- inject流程：控制边界排空；未注入基线；安装；在本宿主的业务闸门内通过专用内部请求通路执行故障验证；所有必要rank命中且消费才返回0并保持开启。内部请求不得重入控制锁；集体通信路径所有rank同步进入，不重放算子。未变化的回答明确报告未变化，按完整logits/有限性记录摘要；不要求回答必须改变。
- 零命中、缺消费、rank不完整时，使用原标准clean及恢复证明；清理完成、审计归零返回4。超时、无法证明恢复或共享路径异常返回5、recovery_required及不可就绪，告诉用户clean或重启步骤。不能以自动clean成功掩盖本次inject失败。
- CPU覆盖：validated与available_unvalidated相同规则；unknown拒绝；旧计数、错owner、错请求、缺rank、单rank拒绝、点存在不执行、消费者缺失、clean失败、超时、异主暂停、内部请求死锁；实机先普通/持久/KV/通信/视觉/B8代表，再按影响范围验证61项和Native4项，不迁移修改后身份的旧L3记录。

## 第二镜像调查（2026-12-07）

124当前为A2/Ascend910B4、驱动25.5.0.b060、固件7.8.0.5.201、CANN9.1.0、torch_npu2.10.0.post4，rc1镜像为vLLM-Ascend0.26rc1。已有环境实测不能替代新镜像兼容证明。

|官方候选|找到的依据|仍缺什么/本次结论|
|---|---|---|
|v0.27.1rc1|官方安装页列A2镜像、CANN9.1.0、torch_npu2.10.0.post4；“Validated hardware and software stack”列HDK26.0.RC1。|与现机驱动不同；没有找到25.5.0.b060的完整兼容依据。不称不兼容，也不直接启动。|
|v0.23.0.post1|官方v0.23.0文档列A2 post1镜像及CANN9.1.0；v0.23.0 Dockerfile也以9.1.0-910b为基底。|HDK链接指向CANN9.1发布说明，但本次未能取得该页兼容表；Qwen3.8及量化制品支持亦未证实。作为待核候选。|
|v0.13.0|官方安装页推荐HDK25.5，CANN8.5.0、torch_npu2.8.0。|驱动代际有依据，但本机Qwen3.8架构和量化链尚无支持证据，不能用其他模型代替当前61项状态表。|
|v0.28示例|已核官方release列表及版本表，未找到该发布条目。|不猜镜像tag，不把“未找到”写成“绝不存在”。|

直接来源：

- [官方版本矩阵](https://docs.vllm.ai/projects/ascend/en/main/community/versioning_policy.html)
- [v0.27.1rc安装要求](https://docs.vllm.ai/projects/ascend/en/v0.27.1rc/getting_started/installation.html)
- [v0.23.0安装与post1镜像](https://docs.vllm.ai/projects/ascend/en/v0.23.0/installation.html)
- [v0.23.0 Dockerfile](https://github.com/vllm-project/vllm-ascend/blob/v0.23.0/Dockerfile)
- [v0.13.0安装要求](https://docs.vllm.ai/projects/ascend/en/v0.13.0/installation.html)
- [官方release列表](https://github.com/vllm-project/vllm-ascend/releases)

当前没有已核实“现有驱动＋当前Qwen3.8量化制品＋第二官方镜像”的完整组合。M2先在已验证0.26环境做因果负例和回归；跨镜像实测由.87/0.30承担，蓝区新镜像候选补齐兼容证据、digest、磁盘及无设备预检后再安排。没有拉取镜像、升级驱动或启动额外窗口。若之后验证候选可用，逐项输出61个Python公开名四态及4个Native依赖名状态，不预填通过。

模型架构补查：124实际只读config的 `architectures=[Qwen3_5ForConditionalGeneration]`、`model_type=qwen3_5`，text_config为64层、hidden_size5120。官方 [vLLM0.23注册表](https://github.com/vllm-project/vllm/blob/v0.23.0/vllm/model_executor/models/registry.py) 已有这个架构；[vLLM0.13注册表](https://github.com/vllm-project/vllm/blob/v0.13.0/vllm/model_executor/models/registry.py) 无此项。因而不能仅凭目录叫Qwen3.8就排除0.23，也不能因0.13的驱动建议吻合就选它。0.23仍须核对量化制品/Ascend实现及完整驱动配套，当前尚未上卡。

## .87一次性输入和验收输出

输入：镜像digest；驱动/固件/CANN/torch/torch_npu/vLLM/Ascend版本；模型与量化config及SHA；TP/EP/PCP/DCP实际组成员；启动参数及插件/扩展；真实绑定类、MRO、包装链和来源；请求文本/图片与token manifest；Native动态依赖/符号。复用已有3193公共Python文件一致证明，不重复索取源码。

按实际norm、PreparedLinearInput/Tensor、PCP/非PCP、decoder及多模态RoPE分支提供观测：调用顺序、张量shape/dtype/layout、有效token与padding、目标/消费者关联、rank和请求ID。只有现场走过且消费/恢复通过的组合才标validated；其余按探测结果给四态。Native验证附.so/build/deps/SHA，原始日志与错误回溯、全rank审计及恢复结果。V4的post-prepare三通信路径单仍有效，不因M批次自动获得注入资格。
