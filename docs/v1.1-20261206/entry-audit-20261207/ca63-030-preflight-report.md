# ca63 / .86 同镜像 0.30 无设备预检

结论：源码守卫检查已完成；不能说底座因 TP 源码变化而整体拒绝，也不能说 29 项已能开启。跨环境实测通过仍为 **0**。

## 身份与范围

- 镜像 ID：`74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db`，与黄区指定镜像一致。

- ca63 源码提交：`1aa0d59d5c585949a3f33d82b90e7861a00b3c19`；源码清单：`5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`。

- wheel：`c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574`；已安装的 155 个 Python 文件逐字节核对通过。仅安装目录导入；未挂设备、未启动模型、未初始化 TP。

## 底座接口

三个函数 execute_model、sample_tokens、compute_logits 的真实 0.30 源码声明存在，参数形状能被现有包装接收。Qwen3.5 的 compute_logits 继承自 Qwen3VL。get_tp_group 已在无设备、只读驱动库容器中独立导入；torch.distributed 的 get_world_size/get_rank/all_gather_object 已导入并检查签名。

完整 runner/model 导入仍未通过：不挂驱动库时缺 libascend_hal；补挂真实驱动库后，Triton 在导入时查询 SoC，由于无设备而失败。保留这两份原件；没有伪造设备返回值或把 AST 检查称为运行时验证。实际帧协议、TP 成员和绑定身份必须现场验证。

## 全部 StackAdapter 守卫

|键|结果|
|---|---|

|attention.backend|DRIFT_ACCEPTABLE|

|gdn.device|DRIFT_REJECTED|

|gdn.kernel|MATCH|

|mla.backend|DRIFT_REJECTED|

|mla.model|DRIFT_REJECTED|

|mla.rotary|DRIFT_REJECTED|

|native.decoder|DRIFT_ACCEPTABLE|

|native.norm|DRIFT_ACCEPTABLE|

|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.prepared|DRIFT_ACCEPTABLE|

|rope.attention|DRIFT_ACCEPTABLE|

|rope.kernel|MATCH|

|sampling.exponential|DRIFT_REJECTED|

|tp.communicator|DRIFT_REJECTED|

|tp.parallel_state|DRIFT_REJECTED|


共 MATCH 2、DRIFT_ACCEPTABLE 6、DRIFT_REJECTED 7。C17/C20 的 Engine step/free_request/free 另有 3 个固定字节比较，均漂移拒绝；它们不是 C36 的同一准入条件。词表归属没有 lm.vocab 源码键，需要实际分片元数据。

## R1/R2 的 29 个名字

依据封存双 rank 初始化原件列出 ca63 实际直接调用的源码键；0.30 条件分支仍须现场核实。global GDN 与 PreparedLinearInput 条件检查单列于 JSON，不按契约关联直接扩大拒绝范围。

|名字|直接源码守卫|结果|
|---|---|---|

|activation.bitflip_exponent|无直接源码键|仍需运行时绑定/消费证明|

|activation.bitflip_sign|无直接源码键|仍需运行时绑定/消费证明|

|activation.inf|无直接源码键|仍需运行时绑定/消费证明|

|activation.nan|无直接源码键|仍需运行时绑定/消费证明|

|activation.precision|无直接源码键|仍需运行时绑定/消费证明|

|activation.random|无直接源码键|仍需运行时绑定/消费证明|

|activation.swiglu_precision|无直接源码键|仍需运行时绑定/消费证明|

|activation.zero|无直接源码键|仍需运行时绑定/消费证明|

|lm_head.vocabulary_collapse|无直接源码键|仍需运行时绑定/消费证明|

|mlp.contribution_loss|无直接源码键|仍需运行时绑定/消费证明|

|norm.output_gain|无直接源码键|仍需运行时绑定/消费证明|

|norm.variance_over|无直接源码键|仍需运行时绑定/消费证明|

|norm.variance_under|无直接源码键|仍需运行时绑定/消费证明|

|projection.input_attenuation|quant.dynamic|DRIFT_ACCEPTABLE|

|projection.nonfinite|无直接源码键|仍需运行时绑定/消费证明|

|quant.activation_requant|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.batch_scale_crowding|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.requant_path|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.rounding_bias|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.saturation|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.scale_overestimate|quant.dynamic|DRIFT_ACCEPTABLE|

|quant.scale_transfer_corruption|quant.dynamic|DRIFT_ACCEPTABLE|

|weight.bitflip_sign|无直接源码键|仍需运行时绑定/消费证明|

|weight.precision|无直接源码键|仍需运行时绑定/消费证明|

|weight.random|无直接源码键|仍需运行时绑定/消费证明|

|weight.requant_bias|无直接源码键|仍需运行时绑定/消费证明|

|weight.scale_corruption|quant.dynamic|DRIFT_ACCEPTABLE|

|weight.sign_corruption|无直接源码键|仍需运行时绑定/消费证明|

|weight.zero|无直接源码键|仍需运行时绑定/消费证明|


## 新发现：W8A8 角色全名识别

真实导入确认 0.30 类全名为 `vllm_ascend.quantization.methods.w8a8.w8a8_dynamic.AscendW8A8DynamicLinearMethod`。ca63 的 capability_inventory.py:200 只接受旧全名（少一级 `.w8a8`），所以即使 quant.dynamic 结构检查可接受，真实实例使用新全名时仍不能形成 w8a8 已知事实。尚未加载实际模型；这里确认的是类身份与识别代码的不一致。

R1/R2 中有 15 个名字明确依赖这一事实：

- `projection.input_attenuation`

- `quant.activation_requant`

- `quant.batch_scale_crowding`

- `quant.requant_path`

- `quant.rounding_bias`

- `quant.saturation`

- `quant.scale_overestimate`

- `quant.scale_transfer_corruption`

- `weight.bitflip_sign`

- `weight.precision`

- `weight.random`

- `weight.requant_bias`

- `weight.scale_corruption`

- `weight.sign_corruption`

- `weight.zero`


不是故障数学或控制层需要下沉；修复提案见 [ca64-w8a8-recognition-proposal.md](ca64-w8a8-recognition-proposal.md)。未修改候选。

## 驱动可行性与下一窗口

镜像 CANN 9.2.1 兼容字段包含宿主驱动的 V100R001C23 族；固件在驱动声明范围内。这支持提出运行检查，但不是已经实测通过。详见 [兼容性记录](ca63-030-driver-compatibility-notes.md)。待识别修复决定后，另行报批 124 卡2/5 的 0.30 + Qwen3.8 + TP2 R1 窗口；不自行占卡切镜像。

## 跨环境统计

直接复用已实测 0、修改后已实测 0、不可用已实测 0、需开发已实测 0；38 个契约均尚未在第二环境完成运行验证。源码层面的接受/拒绝数量见上表，不能换算成泛化通过率。.86 方案仍撤回待审批。
