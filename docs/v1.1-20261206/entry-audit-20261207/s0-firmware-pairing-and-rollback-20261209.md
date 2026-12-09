# 124 目标固件、配套与回退核查

> 2026-12-09 追加复核：SP XML 未列 6000 不再作为 RUN 升级的独立阻塞；新旧八个固件镜像 NVCNT 均为 0；26.1.0 驱动已在本机内核无安装编译通过（41/41 模块）。回退仍未获保证，尚未升级。以 [升级前复核](s0-preupgrade-reassessment-20261209.md) 为最新结论，下文保留此前调查背景。

2026-12-09。目标包及包级配套已确认；本机固件适配和可执行的回退方案尚未闭环。本轮只下载、验签、静态审查和只读查询，没有安装、刷写、重启、停止服务或操作 `/dev/sdb`。

## 1. 已取得的准确目标

| 材料 | 字节数 | SHA256 |
|---|---:|---|
| Ascend-hdk-910b-npu-driver_26.1.0_linux-aarch64.run | 131015111 | `da22c9ebe07bb5cff8b6de02d34b32ed371f33a16f130f6c6392ef5d8ab9cd66` |
| Ascend-hdk-910b-npu-firmware_9.0.0.8.200.run | 285660 | `6fcb821800539a83618e6b65970bd0f7c43a4a7deeb7088ee6f2e94c89717350` |
| Ascend-hdk-910b-npu-firmware_9.0.0.8.200.hpm | 231094 | `1813b550764821c73a3b076220a524af5676ea378511bcc83da2745d6cfb3ce7` |
| Ascend-hdk-910b-npu_26.1.0_linux-aarch64.zip | 130510101 | `6e9c8be2b1d60f32260f54623f46b01b044594bc15ba337c65b8b25a2a01f7a7` |

来源：[官方 RUN](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Ascend%20HDK/Ascend%20HDK%2026.1.0/Ascend-hdk-910b-npu-firmware_9.0.0.8.200.run)、[官方 HPM](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Ascend%20HDK/Ascend%20HDK%2026.1.0/Ascend-hdk-910b-npu-firmware_9.0.0.8.200.hpm)、[官方一键包](https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/Ascend%20HDK/Ascend%20HDK%2026.1.0/Ascend-hdk-910b-npu_26.1.0_linux-aarch64.zip)。三份新材料的 `.asc` 均取得，GPG 返回 0、GOODSIG、VALIDSIG；签名指纹为 `B1000AC38C41525A19BDC08799AD81DF27A74824`。指纹已在前次研究中与华为官方安全手册核对。独立 keyring 的 ownertrust 为 undefined，未修改系统信任库。

一键包的内层 ZIP 同时包含上述驱动和固件 RUN，两个 SHA 与独立包完全相同；`version.xml` 明确写固件 `9.0.0.8.200`，固件 `version.info` 写 `package_version=26.1.0`。这是包级配套证据，不再根据文件日期推测。

新版下载接口目前列出的是 **26.1.1 + 9.0.0.9.220**，并非本次目标。先前文档中出现的 `9.0.0.6.200` 只是未证实线索，应由本次准确结果取代。

材料已保存于 124 项目目录 `/home/dcat-q38-full-20261201/qwen4-s0-20261208/materials/`；本地新材料在 `.codex-tmp/s0-hdk/research-20261209/`。一键 ZIP 不纳入 Git；小型原件包为 `releases/qwen4-s0-20261208/s0-firmware-materials-20261209.tar.gz`，506652 字节，SHA256 `be37ab28b263f62f991882ac47cc576905f5147c3c947988d85ff6341ee66b16`。详见同目录机器回执 `s0-firmware-materials-receipt-20261209.json`。

## 2. 包级配套与本机支持必须分开

| 核对项 | 结果 |
|---|---|
| 26.1.0 驱动 ↔ 9.0.0.8.200 固件 | 官方同一交付包内精确配对；双方版本声明覆盖对方 |
| 两张卡实际 PCI 身份 | 都为 `19e5:d802 / 19e5:6000`；现场 NPU 名称 910B4 |
| 驱动 `driver.xml` 的 Model | 包含该完整身份，匹配 |
| 固件 `version.xml` 的 SupportModelUID | 列出 3000–3006、4000、4001，没有 6000；待厂商解释 |
| 当前系统 | openEuler 20.03 LTS SP3，`4.19.90-2112.8.0.0131.oe1.aarch64` |
| 目标包预编译内核目录 | 没有当前内核；`os_version.csv` 没有本机这一行。未尝试编译、加载或安装 |
| 官方整机兼容表 | 前次取得的 Atlas 800T A2 / 26.1.0 表没有当前组合；实际整机是 TaiShan 200 2280，不能冒用 Atlas 整机认证 |

固件 XML 是 SmartProvisioning 交付选择信息。缺少 6000 **不等于已证明 RUN 固件不支持这张卡**，但也不足以批准给它刷写。驱动清单包含 6000 同样不能替代固件支持证明。没有预编译内核也不等于不能从源码构建，但编译成功与官方支持是两件事。

版本声明的另一处重要边界：

- 当前 b060 驱动：`compatible_version_fw=[7.0.0,8.9.9]`，未覆盖目标 9.x。
- 当前 b060 固件：声明的驱动范围到 `[25.0,25.5.]`，未覆盖 26.1。
- 目标驱动：`compatible_version_fw=[7.0.0,9.9.9]`。
- 目标固件：声明含 `[26.0,26.1.]`，也含旧驱动区间 `[25.0,25.5.]`。

这些是静态声明，不是执行检查的实际结果。不能据此声称“只升级驱动且保留旧固件”已获支持，也不能声称“新固件装好后仅恢复旧系统盘”就兼容。准确的目标配套已经确定；本机支持仍需补证。

## 3. 固件回退怎样做、当前缺什么

### 已核实的机制

固件 RUN 的 `run_firmware_install.sh` 会通过 `upgrade-tool` 将 `upgrade.cfg` 中 HBOOT1a、HBOOT1b、HiLink32、HiLink60 写入设备，并在成功后设置兼容列表。`run_firmware_uninstall.sh` 仅移除主机侧文件，没有刷回旧固件的动作。因此 **uninstall、覆盖旧 firmware 目录、还原根分区都不等于固件回退**。

目标包还会处理设备的最低能力版本限制：读取 `--hw_base_version`，遭遇版本拦截时返回错误并建议最低版本。其 `version_cap.map` 最后一项为 `238,7.8.0.2.212`；这是诊断映射，不能从它推导出所有 7.8 包都能回刷。当前两个设备基础值均为 0 是升级前事实，不保证升级后不变。

固件 XML 的 `ActiveMode=ResetOS`，安装脚本提示重启生效。这支持“需要 Host 重启”的判断，不能推导所有异常场景都只需 reboot，或都必须断电。

### 回退处理分支（准备稿，尚不能执行）

1. **系统能启动，NPU 能枚举**：保留各设备组件版本、兼容/最低能力值、安装日志；按厂商确认的顺序，使用适用于这块板的旧版官方签名固件恢复 Flash，再恢复与它配套的驱动和系统，按说明重启。回退操作必须包括四个组件及兼容信息的核对。本机新旧跨版本的工具选择、卸载顺序、是否存在过渡版本尚未取得专用说明，所以没有编造可复制的刷写命令。
2. **系统无法启动但固件仍正常**：可以使用已经验证可进入的 BMC 救援环境恢复系统分区；这仅处理主机。若 Flash 已换成 9.x，不能据此宣布 b060 恢复完成。
3. **NPU 丢失、带内工具不可用或两卡刷写结果不一致**：保留首次日志，停止业务恢复。官方 A2 案例存在带外 HPM 路径，但按整机型号分流。本机 TaiShan/6000 是否支持该路径、哪个 HPM 能回退到原版、操作期间的电源要求尚未确认；现有 BMC 登录和救援成功不证明 NPU HPM 回刷能力。
4. **出现版本拦截或 CRC 错误**：不修改兼容列表、不绕过检查、不强刷。官方 A2 案例对此要求使用适配版本或联系厂商；不能承诺旧包必然可装。参见[官方案例](https://www.hiascend.com/document/caselibrary/detail/topic_0000002269409397)。

### 回退材料现状

- 当前原版：`25.5.0.b060 / 7.8.0.5.201`。精确 b060 官方固件安装包及签名仍未取得。
- 已有公开的 `7.8.0.5.201.run` 实际是 **b061**，与已保全 b060 的四个镜像 **4/4 SHA 不同**；不能称为原版回退包。
- 完整系统分区冷备份和恢复到普通镜像文件的哈希、文件系统检查通过；没有完成恢复副本启动和 NPU 验收，也不覆盖 NPU Flash。
- 新取得的 HPM 是 **目标版本 9.0.0.8.200**，可作为候选修复材料保留，绝不是旧版回退包。

要把本节改成可执行回退手册，还需取得：适用于本机的旧版 RUN/HPM 和签名；9.0.0.8.200 到该版本的明确回退许可、顺序和工具要求；最低能力版本/兼容列表的处置；带内失效时适用于本机的带外恢复流程。具体确认问题见 `s0-firmware-vendor-confirmation-20261209.md`。未向任何第三方发送。

## 4. 资料适用范围与结论

[HDK 26.1.x 官方入口](https://www.hiascend.com/doc_center/source/zh/HDK/2610/UseGuide/index.html)要求通过版本说明取得完整配套、兼容及升级影响。[A2 安装文档](https://support.huawei.com/enterprise/zh/doc/EDOC1100591781/cb91d9dc)本轮仍返回 HTTP 403；不能以下载包可获取代替正文已经核实。[CANN 官方升级说明](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/softwareinst/instg/instg_0028.html)给出同时升级时先固件再驱动的通用顺序，但不证明本机跨版本回退。Atlas 200I A2 的 310B 回退文档未用于本机放行。

结论：**目标包已补齐，26.1.0/9.0.0.8.200 包级配套已验证；整机/内核及固件 6000 支持、可靠固件回退仍未补齐。保持暂不升级。** rc1、LATEST、产品代码和 NPU 运行状态未改变。
