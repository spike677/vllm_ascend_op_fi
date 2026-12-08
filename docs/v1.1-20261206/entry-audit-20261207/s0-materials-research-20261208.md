# S0 回退包与官方配套资料续查

2026-12-08。结论：S0 有新增材料，S1 前提仍未满足。未停止服务、未升级驱动或固件、未重启。原授权继续有效，不需要重新申请相同维护范围。

## 已确认

- HDK 26.1.0 ARM64 run 包 SHA256 为 `da22c9ebe07bb5cff8b6de02d34b32ed371f33a16f130f6c6392ef5d8ab9cd66`。PGP 返回 GOODSIG、VALIDSIG，完整指纹 `B1000AC38C41525A19BDC08799AD81DF27A74824` 与[华为官方安全手册](https://obs.cn-north-1.myhuaweicloud.com/hweuleros/doc/en/2.5/EulerOS%20V2.0SP5%20Security%20Guide.pdf)印刷页 63（PDF 第 71 页）相同，已提取文字并渲染核对。公钥由 Ubuntu 公钥服务器按完整指纹取得，身份由华为手册确认。验证使用本项目独立 keyring，没有修改系统信任库；GPG 的 TRUST_UNDEFINED 是该 keyring 未设置 ownertrust，已保留原始输出，不把此提示隐藏。
- 只读解析 run 压缩载荷确认：Version=26.1.0，Innerversion=V100R001C10SPC008B221，compatible_version_fw=[7.0.0,9.9.9]。未执行安装器。
- [官方 Vision SDK 发布说明](https://raw.githubusercontent.com/Ascend/VisionSDK/master/docs/zh/release_notes_vision.md)和[RAG SDK 发布说明](https://raw.githubusercontent.com/Ascend/RAGSDK/master/docs/zh/release_notes.md)均列 HDK 26.1.0 / CANN 9.1.0 配套；内容已下载记 SHA。这只确认软件配套，不确认本机硬件、内核、旧固件或降级路径。
- [官方 HCCL 8.5.0 构建文档](https://gitcode.com/cann/hccl/blob/8.5.0/docs/build.md)链接的 `ascend-cann` OBS 归档提供 b061 驱动与 7.8.0.5.201 固件。固件已下载并通过同一公钥验签，SHA256 `1f72930ff88cec6bd71586fb66a2e165f9cb4c35f2cb6ea712a0275268551ffd`，284302 字节。载荷包含 HBOOT 和 HiLink 镜像；Version=7.8.0.5.201，但 package_version=25.5.0.b061，不能声称它与原 b060 交付包相同。

## 精确 b060 搜索结果

- 本轮补查 /var/cache、/usr/local/Ascend、ascend_seclog 安装和操作日志，及本地 Downloads、CodexArchives 文件名，均未找到精确安装包或原始下载记录。早先 /home、/root、/opt、/tmp 搜索也没有找到；仅找到 25.5.2。
- 官方社区公开 25.5.0 的内部版本是 V100R001C23SPC005B219，当前 b060 是 V100R001C23SPC003B219，不能替代。
- HCCL 文档明确链接 b061，HEAD 200；同目录按命名规则尝试 b060 返回 403。403 只能说明当前公开访问未成功，不能据此断言对象不存在。
- 公开搜索能找到 b060 的使用记录，没有找到可验证下载地址。尚需原部署者的包位置或厂商交付渠道线索，已向负责人询问。

## 官方配套缺口

1. [HDK 26.1.x 官方目录](https://www.hiascend.com/doc_center/source/zh/HDK/2610/UseGuide/index.html)及[CANN 9.1 安装指南](https://www.hiascend.com/doc_center/source/zh/CANNCommunityEdition/910/softwareinst/instg/instg_0101.html)定位到 A2 安装文档 [EDOC1100591781](https://support.huawei.com/enterprise/zh/doc/EDOC1100591781/cb91d9dc)。正文请求返回 403，尚未取得对应安装、降级及固件要求，不以旧 Atlas 9000 文档代替。
2. [官方兼容性助手](https://www.hiascend.com/hardware/compatibility)公开查询已归档：产品表没有 TaiShan 200 Model 2280；Atlas 800T A2、解决方案 26.1.0 的 21 条记录没有当前 openEuler 20.03 SP3 / 4.19.90-2112.8.0.0131.oe1.aarch64。不能用其他机型或相近内核放行，也不能把“未查到”写成“已确认不兼容”。查询参数与原始 JSON 随原件包保留。
3. 找到的旧固件包声明 compatible_version_drv=[23.0.0,23.0.0.],[24.0,24.0.],[24.1,24.1.],[25.0,25.5.]。这与新驱动单侧的宽泛固件范围不足以构成双向兼容证明；保留当前固件是否允许，或升级至 9.0.0.6.200 后如何官方回退，仍待专门资料。
4. 原有 PSU 2 输入丢失告警仍可从 IPMI 读到；PS1 存在。未确认是否为计划单电源运行，未清除告警、未操作电源。此项在实际维护前复核。

## 归档与后续

机器回执：`s0-materials-research-receipt.json`。原件包：`releases/qwen4-s0-20261208/s0-materials-research-20261208.tar.gz`，SHA256 `3d6b26db49e693e109ef7146c93ceec91116d1187baf0bfad4ff347e44c357b2`，2174835 字节。内含逐文件 SHA 清单、兼容表原文、访问结果、验签输出、公开公钥、官方安全手册与指纹页、软件配套说明及旧固件包。

继续条件不变：精确 b060 包及验签、对应官方安装回退步骤、实际硬件/内核支持、固件保留或可回退方案全部满足后，才按 `s0-upgrade-runbook-20261208.md` 进入 S1–S4。rc1、LATEST、ca63、ca65 均未改动。
