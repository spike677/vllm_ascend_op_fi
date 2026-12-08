# P1：E1–E4 实验阶梯与部署身份

2026-12-08；状态：准备与源码核查，未批准任何新增 NPU 窗口。

ca65 当前 R1 完成、标准清理和独立复核后停止后续窗口。ca65 字节不改；新范围用 ca66，在 P1 审批后实现。rc1、标签、LATEST、故障数学、配方参数、Native 20/26/41 均不在本次改动范围。

|阶段|唯一拟改变的变量|必须保持的对照条件|进入条件和产出|
|---|---|---|---|
|E1|软件栈从既有 0.26 到 0.32|同一 Qwen3.8 制品、TP2、V1、请求/顺序/seed、MTP 关闭、相同 prefix-cache 设置；模型与启动参数逐项登记|ca66 源码契约审查、无设备检查和 0.26 回归通过后，单独报批 0.32 V1 窗口；输出真实绑定、消费、恢复、双 rank 审计和差异|
|E2|V1 runner 到 V2 runner|E1 同一镜像/模型/硬件/请求和其他参数；仍关闭 MTP|E1 通过且 V2 帧、请求行、采样、页面释放契约补齐后单独报批；不能把 kit 导入成功当作 V2 采集成功|
|E3|Qwen3.8 到实际 Qwen4 模型制品|E2 已验证的 0.32 + V2 镜像和硬件；不同时开启 MTP、改变 TP 或缓存策略|收到黄区模型/量化/镜像原件，完成语义角色与模型前提审查后单独报批；先审通用族 20 名，不承诺 20 名全部可用|
|E4|从蓝区到黄区 .86 的部署地点和硬件身份|明确匹配前一阶段的镜像、模型制品、runner、TP、请求、参数和候选 SHA|由负责人批准并转交任务书；黄区实测后逐项判断，不能以同属 A2 代替现场证据|

E1 的“软件栈”包括镜像内 vLLM、vllm-ascend、torch/torch-npu、CANN 的关联变化，必须逐项记录；它不是“只变一个 Python 版本”。同一候选须同时支持对照两端；不同候选的结果不能无说明地充当只改变软件栈的实验。

公开 Qwen4 0-day 参考镜像与 v0.32.0rc1 不是同一个软件栈。若黄区实际组合必须采用参考镜像中的更新版本，就不能把“换模型 + 换镜像”记作 E3 单变量实验：先补一个独立软件栈对照并报批，或明确报告无法构造该对照。不能为了维持表格而声称 Qwen4 在 0.32 已适用。

MTP 层存在不等于启用了 MTP。实际启用 speculative/MTP 后，应另设子实验，检查 accepted/rejected token、logits 行和请求归属；不混入 E2 的 runner 变量。EP 开启、TP 变化及 prefix-cache 变化也分别登记并审查。

## 部署身份与影响报告

|字段|原件来源与口径|
|---|---|
|hardware.soc、hardware.sku|npu-smi/设备信息原件中的芯片与 SKU，保留每张物理卡的对应关系|
|hardware.product_series|明确记录 A2/A3/950；以设备资料和现场原件为依据，不从镜像 tag 推断|
|hardware.dies_per_card|每张物理卡的 die 数与设备编号映射；缺失记 UNKNOWN，不能从 TP rank 数推断|
|driver_version、hdk_version|分别保存驱动与 HDK 版本及原件来源；两者不能互相替代|
|hardware.firmware|固件原件；本轮只读，不升级|
|image_digest、软件/算子/Native 清单 SHA|使用实际安装字节和架构 manifest，不只记可变 tag|
|model_artifact_manifest_sha256|模型全部文件清单，包括所有权重分片、config、量化说明和 tokenizer；本轮尚未收到黄区 Qwen4 原件|
|runner 与执行方式|V1/V2 的实际类/源码，eager、MTP、prefix cache、chunked prefill、并发和 TP/EP 组原件|

只读工具 `tools/deployment_impact_report.py` 已增加产品系列、die 数、驱动/HDK 字段。缺失信息仍是 UNKNOWN，只生成审查范围，不给兼容、恢复或准入结论。新增字段不进入 ca65 冻结产品。本次 18 项 CPU 测试通过，包括单独改变硬件字段与缺失字段不推断两个用例。

第 26 行的 3072/5120 是模型维度与故障数学前提；第 20 行核对本地输入整行宽度与 residual 相等，不应把第 26 行的两个常量套给它。两者均不归为硬件限制。

## 仍待负责人转来的现场事实

1. .86 实际 Qwen4 镜像 digest、vLLM/vllm-ascend/CANN/驱动/HDK 版本、runner、MTP 和 prefix-cache 设置。
2. 实际模型、量化方案、制品全清单与权重来源；能否在蓝区取得同一制品。
3. .87 的芯片 SKU、A2/A3 产品系列、每卡 die 数和驱动/HDK 原件。

收到之前只做 P1 准备；不下载模型权重、不启动 Qwen4 NPU 服务、不升级驱动、不删除证据，也不向黄区发送安装/注入任务。
