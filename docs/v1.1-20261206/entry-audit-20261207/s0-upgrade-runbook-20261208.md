# 124 HDK 26.1.0 维护执行手册

状态：**暂不升级；只执行系统备份与救援恢复验证**。负责人最新指令取代此前门禁满足后自动升级的安排。以下 S1–S4 仅保留为后续方案，不执行安装；救援维护单独记录于 s0-system-backup-and-rescue-20261208.md。授权原文：附件 `da56ae1e-7a12-4e4d-bd8e-2adc0924cf86`。

## 当前材料与缺口

- ca63 的 14 个窗口及 ca65 R1 共 15 个原件包，本地和 124 SHA 全部一致，见 `s0-dual-custody.json`。
- Qwen4 固定 revision 的 37 个文件（14 个权重分片）已完整下载、逐文件 SHA 一致，见 `s0-qwen4-download-receipt.json`。下载前 /home 可用 138.04 GiB，下载耗时 937.25 秒；未执行仓库脚本，未操作 /dev/sdb。
- 华为官方 OBS 的 26.1.0 ARM64 `.run` 及 `.asc` 已取得。驱动大小 131015111 字节，SHA256 `da22c9ebe07bb5cff8b6de02d34b32ed371f33a16f130f6c6392ef5d8ab9cd66`。PGP 验证已通过，完整指纹与华为官方安全手册一致；未执行安装包，见 `s0-materials-research-20261208.md`。
- 精确回退包 `Ascend-hdk-910b-npu-driver_25.5.0.b060_linux-aarch64.run` 尚未取得（此文件名按现有包命名规则列出，须以原包版本信息核实）。对 /home、/root、/opt、/tmp 的本地包搜索未找到 b060；找到的 25.5.2 不是目标。
- 公开 25.5.0 RPM 内部版本 `V100R001C23SPC005B219`，当前 b060 为 `V100R001C23SPC003B219`，不能替代精确回退包。
- 26.1.0 RPM 的 `compatible_version_fw=[7.0.0,9.9.9]` 只是包内元数据，尚不能替代固件升级要求的官方说明。当前固件 7.8.0.5.201 保持不动。
- 910B4 + 当前实际内核的官方支持、26.1.0 安装/降级步骤、硬件专属配套说明尚需归档（官方 SDK 发布说明已确认 HDK 26.1.0 / CANN 9.1.0 配套，但不证明本机内核和固件兼容），不能用相近系统版本代替。
- BMC `51.62.9.124` 已通过独立跳板机 `123.60.231.86:2167` 成功登录。现已实际启动官方 ARM64 救援 ISO，确认串口 shell、LVM 识别和独立备份存储可达；正在进行冷备份，详见 `s0-system-backup-and-rescue-20261208.md`。发现现存 PSU 2 输入电源 Critical 告警，未清除；本次仅正常重启救援，没有强制断电，也没有升级。

官方包地址：<https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Ascend%20HDK/Ascend%20HDK%2026.1.0/Ascend-hdk-910b-npu-driver_26.1.0_linux-aarch64.run>。华为要求校验软件签名的说明：<https://support.huaweicloud.com/intl/en-us/bpicg-bms/en-us_topic_0000001163456401.html>。

## 自动门禁

逐项回执齐全后先报告，不自动进入 S1：双份原件及基线复现包；精确新旧包或经过验证的系统回退方案及官方安装回退步骤；910B4/当前内核支持；不改固件或有官方固件回退步骤；独立 BMC/控制台可接管。负责人最新指令为“条件满足后再告诉我，暂不升级”，本轮不执行 S1–S4。

## S1–S4 顺序（门禁满足后）

1. S1 保存所有容器、服务、自动重派、NPU 进程、驱动/固件/内核和挂载状态及 SHA，按归属有序停止，确认 NPU 无进程；按已归档的官方步骤安装和重启。具体安装/回退命令在官方手册核实后补齐，当前不提供猜测命令。不删除任何镜像、容器或证据。
2. S1 重连后核对全部设备、版本、兼容状态和设备映射。BMC 恢复由确认的独立入口操作；主机失联时不得依赖主机本身提供跳转。
3. S2 按封存配置先跑 0.26 普通推理，再用 ca63 固定包跑 `activation.precision`、`norm.variance_under`、`quant.saturation`、`quant.batch_scale_crowding`。B8 两轮各八题按 choice index 对齐，回答/完整 logits 对 c22，命中/消费和双 rank 审计核实。只称升级后四项冒烟，不称 61 项回归；不测试 0.30。
4. S2 失败保留首次原因及原件，按已核实的步骤回滚 b060、重启、重跑冒烟、恢复服务并报告，不进入 S3。
5. S2 成功按记录恢复其他服务，核对维护前后状态；S3 在官方 Qwen4 镜像分别普通运行 Qwen3.8 W8A8 和 Qwen4 W4A8，不安装本项目组件。TP2、eager、MTP/prefix cache 关闭、文本、上下文 1024、max-num-seqs=1、PLE CPU；记录内存峰值、回答、logits。OOM 停止报告，不自行改模型或量化。
6. S3 及 kit-a6 完成后 S4 只读普查、缺口报告，ca66 范围另报审批。

rc1、LATEST、ca63、ca65 不变。每阶段单独记录实际耗时及原件 SHA。并行的 V2/kit-a6 CPU、角色设计及 W4A8 A 方案穷举不授予运行资格。
