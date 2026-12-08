# ca63 / 公开 0.30 源码初检

状态：公开源码初检，尚未替代同镜像无设备检查。候选代码不变；跨环境实测通过 0 项。

## 底座与逐项守卫分开判断

C23/C36/C37/C38 依据运行时组、执行帧、绑定所有权和安装身份。TP 源码守卫拒绝不能直接推导为底座拒绝。实际镜像内接口导入/签名检查仍待下载结束；运行时帧、消费者、真实 TP 组需实机证明。C17/C20 的 Engine 固定 SHA 另列，不能与 C36 混同。

## 全部源码键

以下调用冻结 ca63 的 StackAdapter，输入为已校验清单的公开源码。DRIFT_ACCEPTABLE 仍要求现场结构和消费证明。

|源码键|结果|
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


更正：已审 0.30 结构契约为 6 个；rope.kernel 和 gdn.kernel 为 MATCH。

## R1/R2 的 29 个名字

下面的调用键来自封存 R1/R2 双 rank 初始化原件，而非由共享契约依赖倒推。无直接源码键不代表免除身份、绑定、消费者和恢复检查；0.30 的条件分支还需另外核实。

|名字|0.26 实际调用键在公开 0.30 上的结果|
|---|---|

|activation.bitflip_exponent|无直接源码键|

|activation.bitflip_sign|无直接源码键|

|activation.inf|无直接源码键|

|activation.nan|无直接源码键|

|activation.precision|无直接源码键|

|activation.random|无直接源码键|

|activation.swiglu_precision|无直接源码键|

|activation.zero|无直接源码键|

|lm_head.vocabulary_collapse|无直接源码键|

|mlp.contribution_loss|无直接源码键|

|norm.output_gain|无直接源码键|

|norm.variance_over|无直接源码键|

|norm.variance_under|无直接源码键|

|projection.input_attenuation|quant.dynamic: DRIFT_ACCEPTABLE|

|projection.nonfinite|无直接源码键|

|quant.activation_requant|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.batch_scale_crowding|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.requant_path|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.rounding_bias|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.saturation|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.scale_overestimate|quant.dynamic: DRIFT_ACCEPTABLE|

|quant.scale_transfer_corruption|quant.dynamic: DRIFT_ACCEPTABLE|

|weight.bitflip_sign|无直接源码键|

|weight.precision|无直接源码键|

|weight.random|无直接源码键|

|weight.requant_bias|无直接源码键|

|weight.scale_corruption|quant.dynamic: DRIFT_ACCEPTABLE|

|weight.sign_corruption|无直接源码键|

|weight.zero|无直接源码键|


## 独立的角色识别风险

ca63 的 capability_inventory.py:200 仅识别 `vllm_ascend.quantization.methods.w8a8_dynamic.AscendW8A8DynamicLinearMethod`。公开 0.30 中该类定义于 `vllm_ascend.quantization.methods.w8a8.w8a8_dynamic`。quant.dynamic 的源码契约可接受，并不自动解决这个类型全名匹配问题。尚未加载实际模型，当前只记录风险；不改候选、不把 29 项全部判为拒绝。

GDN 的 device_op.py 源码漂移也单列；是否成为某配方的真实义务取决于实际消费者，不能据此统一否定所有模块名字。

## 后续及审批

等待精确镜像下载后执行离线安装和接口检查，再汇总需要适配的实际门禁。124 驱动 25.5.0.b060、固件 7.8.0.5.201 与镜像 CANN 9.2.1 的兼容性尚未证明；不升级驱动、不自动启动 0.30 NPU 窗口。.86 方案仍撤回待修订审批，未向黄区发出。
