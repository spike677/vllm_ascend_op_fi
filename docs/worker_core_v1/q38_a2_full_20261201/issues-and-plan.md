# P0 问题清单与契约对应

输入以 input-index.json 的文字文件SHA为准。只读黄区文字，不读取/复制其实现。集成分支 codex/blue-q38-a2-full-20261201，基线含r1、r2.1、31和历史公共运行时；只推分支。

## 真正阻塞局部实现的问题

1. **库10 scale入口**：固定镜像实际schema有可选smooth_scales，但已审查W8A8源码第81行实际调用为npu_dynamic_quant(x, dst_type=self.act_quant_type)，不传smooth_scales；pertoken_scale是输出而非当前调用的输入。证据见actual-operator-schemas.json（源码SHA ac9bd6ec…85de）。不能把未传入的smooth_scales当作已有输入副本，也不能偷偷替换为输出scale改写。已向负责人请求：是否允许固定输入的Q/scale参考重算代理，否则该变体关闭。公共Batch不受影响。
2. **库32 E4M3名称与公式冲突**：所给round(x/scale)×scale是均匀量化，不是FP8指数/尾数格式的舍入。请求负责人选择给定公式且诚实命名，或真正E4M3。internal_recompute的FP16公式不受影响。
3. **产品参数透传协议**：registry要求--param传给product，但socket schema只列schema/action/mechanism。现有product CLI也不接受--param。请求可选parameters协议扩展或首版只用固定命名变体；未决前非空参数拒绝，不丢弃、不执行默认注入。
4. **会话摘要不等于逐机制登记摘要**：现有验收 capabilities 的 registration_sha256=null，正式模式为逐机制记录摘要。文字要求64位且作为单一会话摘要，无法直接兼容多个机制。已请求允许明确区分可信部署会话摘要与逐机制登记摘要。未决前拒绝 null/歧义，不伪造正式登记。
5. **库11顺序未核实**：文字只确认activation乘0.5，未给faulty requant的quant/round/clip/dequant顺序。不把单纯gain改写冒充完整重量化；等待负责人确定该命名变体的精确语义。其它已明确的量化变体继续。

6. **库3真实gate边界**：实际 AscendSiluAndMul 直接调用融合 npu_swiglu，没有暴露SiLU后、乘up之前的gate张量。已请求允许明确标注的torch重算效果代理，或保持原语义关闭；未决不替换机制。

## 已消除的问题，不再索取

- 第12行原文在D:/CodexArchives/20261124/yellow-fault-library-row12/库行12_token词表映射坍塌_原文.txt已找到。与批准的lm_head权重行语义兼容；资格写明只复现相应现象。
- 四个部分文字已全部找到并记录SHA。无需黄区源码。
- 26 residual、旧28 legal、8/Qwen旧代理、33/34/25不因历史名单存在而重新开放。

## 保守解释与不阻塞事项

- applied表示写入完成，consumed表示消费者完成；未出现消费者的调用若已经写入，不能抹掉applied来伪造成功，应记录failed且恢复。以第四部分八计数定义为准。
- enable不要求已有活动会话，要求可信session已存在且未激活；否则与“重复enable拒绝”矛盾。status/disable要求活动机制。
- --check沿A期明确返回4/CHECK_REQUIRES_PHASE_B，不发送enable；不自行发明第五种socket action。
- 两份cfe严格按第三部分过滤：PRODUCT_REGISTERED仅FORMAL_PASS，ACCEPTANCE_ONLY仅CPU_PASSED/DEV_VERIFIED。其余仅注释列出，不把未实现项做成可执行section。
- A3 C0的1024/单请求不覆盖Batch B8或已批准库6的8K；A2以各自专用档案验证，身份中包含这些范围。
- 第24行temperature>0；一般temperature=0只用于其它机制。采样器本身变更不必改变其输入logits，最终效果以实际token概率记录，不能要求因果上不可能的上游logits变化。
- 256MiB是持久区域总备份预算，必须主体/scale/派生副本合并核算；不够即不适用，不能只备部分。

## 第三部分对应模块

|契约|蓝区模块/工作|
|---|---|
|registry list/show/enable/status/disable/validate|新dcatpfi_tools.registry，依赖既有ProductClient capabilities，不用旧静态catalog授予资格|
|L0–L3与两轴分类|新dcatpfi_tools.records；L0引用L3；每机制唯一class；最终身份证据完整才FORMAL_PASS|
|generate-l3/export-cfe|新dcatpfi_tools.records/cfe；canonical摘要排除自身、拒绝路径/SHA/缺rank矛盾|
|session-write/查找顺序/权限/inode|新dcatpfi_tools.sessions；显式socket→DCAT_SOCKET→session；同目录原子写|
|产品JSON协议|既有worker_extension.product_cli与product_cli_entry；入口迁出身份范围为dcatpfi_tools.product入口，运行时服务仍在身份内|
|dcat前置解析/模板/退出码|新dcatpfi_tools.dcat_compat，Python兼容层，不冒充C++构建|
|开发者入口|现有入口盘点后加dev显式保护；不存在的入口不伪造对接|
|启动与检查|新experiments/q38_a2_full_20261201统一job.env→cmd.sh；无模型检查和HCCL设备阶段分开标明|
|三层效果/逐rank两owner/失败分类|沿现有公共审查/效果页与外部引擎，补统一封装，不复制Runtime状态机|

## 执行检查点

P0矩阵完成；P1冒烟完成但不授予完整资格。P2第一版及真实Unix socket CPU检查完成，协议问题3/4仍关闭。P3的9、37、三个视觉变体、24、MLP输出、19、持久21/12已通过开发审查；input_gain及19整批重跑已通过，38缺rank负例亦通过开发审查。20四变体与第2行私有格式权重两档均通过开发审查。最新事实见checkpoint-p1-p2.md末节。P4未冻结、无最终身份资格；P5未交付。任何中间提交都不是最终A2版v1。
