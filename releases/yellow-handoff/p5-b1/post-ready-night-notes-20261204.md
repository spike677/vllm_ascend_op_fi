# P5-B.1 READY 后的夜间补充说明（2026-12-04）

本说明是冻结包之外的交接补充。主包、套件ZIP、wheel、标签及截图文件均未修改。READY仍指蓝区模拟dcat环境下host_setup → T0–T7 → rollback通过；不是对所有模型、profile或扩大参数范围的统一资格声明。

## 视觉profile技术身份阻塞

夜间切换到实际Qwen视觉实例后，两个rank上的9个视觉名称在configure前被技术审查拒绝，没有开启注入。冻结技术模板原来取自文本实例缺少视觉塔时的torch.nn.Conv3d类预期，明确不是现场视觉证据；现场实际入口为vllm.model_executor.custom_op.CustomOp.forward。

- 冻结模板：torch.nn.modules.conv.Conv3d.forward；源码SHA d8810912dfd48bd1ecf322986cb1e7452c61a7bf7f400324fe2346269a24d344。
- 实际入口：vllm.model_executor.custom_op.CustomOp.forward；源码SHA 4b4ba01623005d6a93698eaec007a934dd512bf9ec7241090927de819621de2e。
- 蓝区四个视觉代表项的12个扩大范围场景未测，不能写为通过或故障效果失败。
- 黄区遇到同类技术身份拒绝时，保留实际类、签名、源码SHA和拒绝回包；不要通过替换SHA、绕过门禁或借用旧视觉结果继续注入。该问题需要审查实际分派与计算链后形成新的候选技术模板。
- 这不撤销文本套件T0–T7已通过的证据。套件文本profile原本就将视觉项列为不适用。

详见开发线docs/worker_core_v1/q38_a2_full_20261201/night-vision-technical-block-20261204.md及night-qwen-readonly-review-20261204.json。

## 扩大范围观察

20个类别＋部署代表、每个3个场景，共60个计划场景：48个场景有独立原件复核，另12个视觉场景被上述技术身份阻塞。48个结果中29个执行复核无问题、3个配置范围结构化拒绝且未注入、16个失败或刺激无效。另3个旧B8工具无效尝试独立保留，不重复计入。

多项长分段prefill触发请求映射守卫；row40的非有限概率可能导致HTTP JSON失败并进入C。未证明恢复时关闭实例；不因夜间观察扩大现有登记资格。普通文本的两请求由宿主串行，不能宣称模型级并发；B8另有实际同时批处理证据。

## DeepSeek-V2-Lite开发证据

A2、0.26、CANN9.1.0、TP2、EP关闭：18.api_half、22.wrong_row、39.output_proxy各完成一owner一循环开发验证，实际消费者、区域恢复、OFF/health和资源清零已复核。18/22仅top-5 logprob变化，文本/token不变；39op文本/token变为“!!!!”。

这不是正式登记，不代表Qwen、V4或MC2资格。49项只读/路由/开发结果详见开发线night-v2-49-disposition-20261204.md。B.2和v1.1仍为未发布候选，LATEST仍指P5-B.1。


补证更新：蓝区第二次只读窗口已确认两rank的实例_forward_method绑定本对象的AscendConv3dLayer.forward_oot；虽然enable_linear=true，该OOT源码直接调用_forward_conv。源码推断与现场绑定元数据已核对，但未执行视觉前向，也未改变技术模板或放行。后续候选须验证__self__/__func__与已审查类方法身份，并补实际视觉验收；详见开发线night-vision-template-candidate-plan-20261204.md。


R16补齐函数对象身份：两个rank均证明实例分派的__self__为目标对象、__func__就是类上的forward_oot；26份原件SHA重放通过。该补证未执行视觉前向，原技术模板和产品拒绝不变。冻结截图12文件及主包/套件ZIP再次核对均与清单一致，演示仍未启动。


V2后续只读补证（不新增资格）：两rank各26个MoE层的序列并行关闭、存储gate未发现weight_fp32，TP成员[0,1]。全局_EP对象存在但EP配置关闭、MoE ep_group未配置，不能据组对象存在宣称EP启用。真实请求路由/选择/dispatch/combine关联仍待独立验证。全部30个范围/普查/开发窗口和4个套件窗口已关闭并撤销隔离；套件窗口CFE均恢复。接口契约细稿只在开发线，不修改本交付版本。
