# 视觉技术模板修正建议（只读证据，未实现/未发布）

两个rank的实际visual.patch_embed.proj都是AscendConv3dLayer，enable_linear=true，但实例_forward_method绑定到本对象的AscendConv3dLayer.forward_oot。已审查源码中该方法直接调用_forward_conv，最终调用F.conv3d，不读取enable_linear；enable_linear只影响另一条forward_native分支。因此不能仅凭enable_linear=true推断当前是matmul路径。

现场绑定元数据与三份源码SHA已记录在night-vision-dispatch-live-review-20261204.json，26份原件逐文件SHA回放通过。只读普查没有执行视觉前向，故不能当作实际算子调用、效果或恢复证据。

建议后续独立候选：
1. 生成技术模板时必须从视觉实例采集，不再把文本实例缺视觉塔时的torch Conv3d预期当作最终视觉模板。缺现场目标则明确待补。
2. 固定目标类、CustomOp.forward、AscendConv3dLayer.forward_oot、Conv3dLayer._forward_conv及其源码；还要校验实例_forward_method的__self__就是目标对象、__func__就是类上的已审查forward_oot。只比较qualname/SHA不代替函数对象身份。
3. 当前通用observe_callable会把_forward_method这种实例保存的类方法误判为未审查包装，因为它查找类上同名_forward_method。不能泛化放开实例包装；如需支持，采用仅视觉分派的显式规则，保留未知函数、外部self及__wrapped__拒绝。
4. 新候选CPU覆盖：缺视觉塔、错误分派、外部对象绑定、源码漂移、未知包装；再做视觉profile的实际入口、正常请求、代表项注入与恢复。改变准入后按受影响范围说明，不借用本次只读结果替代验收。
5. 本夜不修改冻结P5-B.1的模板、登记、运行时或ZIP，不把修正塞进仅TP启动行为的B.2候选。当前视觉拒绝保持。

这是从夜间普查发现的技术身份缺口，不是已经证明Conv3d机制实现不适用。也不撤销文本T0–T7与回滚证据。


### R16只读补证

第29窗口已补齐两rank精确函数对象身份：绑定self为目标对象，函数与类forward_oot为同一对象；审查见night-vision-function-identity-review-20261204.json。此结论只补齐元数据证明，不改变准入、不执行视觉前向或注入。V2后续MoE/MLA边界见night-v2-moe-mla-adaptation-plan-20261204.md。
