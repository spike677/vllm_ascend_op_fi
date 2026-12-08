# 系统备份与救援验证（未放行升级）

负责人最新指令：先完成备份、救援恢复验证和固件配套核实，满足条件后报告；暂不升级。此前自动进入 S1 的授权已暂停。没有安装、卸载或升级驱动/固件，没有修改 /dev/sdb。救援维护已结束，124 已从原硬盘返回原系统；独立镜像文件的恢复检查全部通过，升级条件仍未满足。

## 已完成

- 当前安装状态保全：启动文件、EFI、全部 /etc、内核模块、驱动/固件落盘文件、DCMI、相关服务文件、KMS 工作目录，以及 GPT、LVM、启动项、服务/容器状态。归档 1,109,387,637 字节，SHA256 `c3d0f8259007488ae4652f8db5faa086938e7179e3a64f0a66355629a722a802`。124 与本地私有副本 SHA 相同。含敏感系统配置的原件仅放私有备份目录，不加入 Git 或交付包。
- 在新建 4 GiB 文件镜像内恢复归档，比较内容与元数据、卸载、只读 e2fsck 均通过，耗时 54.7 秒。只格式化本任务新建的文件镜像，不写真实分区。
- 官方 openEuler 20.03 LTS SP3 ARM64 标准 ISO：4,003,850,240 字节，SHA256 `fac6be30bcbf276c08bd1ebea1ae319406d1f2e99ceb73e041fe01a91451bb0f`，与官方校验值一致；124 和独立跳板机各一份并分别校验。
- 经独立跳板机连接 124 BMC，SOL 可见 `localhost login:`，HTML5 控制台可见主机画面。虚拟光驱曾因 8208 端口证书提示被阻止；负责人已手动处理，但浏览器仍未建立虚拟介质会话。随后用 BMC 支持的 NFS 成功挂载：跳板机临时只读导出官方 ISO，仅授权 124 BMC 地址，不导出私有备份。主机出现 /dev/sr0，完整读取 SHA 与官方 ISO 相同，ARM64 引导文件和救援菜单已核对。不把画面可见当作救援启动成功。

## 尚未完成，不能替代的边界

上面的在线归档只保全列出的文件，不是完整、一致的根分区镜像。随后完成了 root、boot、EFI 的离线完整分区备份，三份均通过接收端完整解压长度和源 SHA 比对，耗时 2452.1 秒，见 `s0-cold-backup-receipt.json`。又分别恢复到跳板机的新建普通文件，重新完整读取的 SHA 与源一致，root/boot 的 e2fsck 和 EFI 的 fsck.fat 都返回 0，耗时 1015.8 秒，见 `s0-cold-file-restore-receipt.json`。这种检查不能代替从恢复副本启动系统/NPU 的实测，也没有覆盖卡上 Flash。回到原硬盘启动不等于从备份恢复启动。

恢复检查使用从 kernel.org 官方源码构建、只放本任务目录的 e2fsprogs 1.46.5；官方源码 SHA 已核对，带 metadata_csum 的小镜像预检通过，没有替换跳板机系统工具。实际根镜像检查有可选的 extent-tree 优化提示，`-n` 全部拒绝，退出 0；没有修复或改写镜像。回执包 20 个文件在本地重新校验通过，包 SHA256 `53fbcdb53d5da3dd3f8afe3f9c0627061dcc3eedb83e0acf7c9ed1e740ea9713`，私有原件不入 Git。

系统根卷 70 GiB、boot 1 GiB、EFI 600 MiB；/home 数据约 881 GiB，不在当前可容纳的系统分区备份范围。VG 空闲为 0，不能直接建传统 LVM COW 快照。保持 /dev/sdb 不动。完整系统分区副本必须使用离线或已验证的一致性机制，并保留独立于 124 的副本。

## 能否只升级驱动

当前不能批准只升驱动。已验签的 26.1.0 驱动包声明 `compatible_version_fw=[7.0.0,9.9.9]`；但本机 7.8.0.5.201 固件的 `compatible_version_drv` 列表最高覆盖到 25.5，没有列出 26.1.0。驱动单侧范围不能代替双向配套证明。

静态检查进一步确认：安装器的预检查读取 `required_package_*_version`，接口检查读取 `required_*`；本次驱动 version.info 没有这些依赖项。检查函数成功不等于已验证这对实际版本。`ver_check.sh` 中接口不匹配的 `--check` 分支甚至返回 0，因此必须审查输出和具体依据，不能只看退出码。本轮没有执行安装器来试兼容。

官方通用说明只规定同时升级时按固件、驱动、CANN 顺序进行，并要求升级后版本配套；它不等于所有升级永远必须同时更换，也不证明本机旧固件可保留。当前缺少适用 910B4 / 本机内核的 26.1.0 正式配套与固件回退依据。若最终必须升级固件，磁盘系统备份不能代替固件回退方案。

官方资料：[救援模式](https://docs.openeuler.org/en/docs/20.03_LTS_SP3/docs/Installation/installation-guideline.html)、[ISO 与校验文件](https://repo.openeuler.org/openEuler-20.03-LTS-SP3/ISO/aarch64/)、[CANN 升级顺序及配套要求](https://www.hiascend.com/doc_center/source/zh/canncommercial/900/softwareinst/instg/instg_0028.html)。

## 救援维护准备

原离线工具曾计划写入生产 /home 项目目录；自动审批拒绝建立生产 /home 可写挂载，该挂载未执行，原工具未用于冷备份。改为在救援 RAM 中执行流式备份，经过固定主机公钥校验的 SSH 传到独立跳板机。工具 SHA256 `34ee41b65dc8426c4774dcfa0f1737e107e79c002745d104d87522f3a352ebce`。检查源设备大小和只读状态，目标至少留出两份未压缩系统分区容量加 10 GiB；接收端重新解压并核对完整字节 SHA。正常接收、错误长度拒绝、截断压缩文件拒绝三项检查通过。

救援前服务、容器、GPT/LVM、网络和启动信息已保全为 `pre-rescue-20261208T130412Z`，所有采集成功，本地私有副本已保存。服务和容器按记录停止后，正常重启到官方 ISO。嵌套 HTML5 KVM 的普通按键变成 Unidentified，未盲选安装；用 KVM 的 Ctrl+Alt+Del 预置组合键正常重启救援，再以 `rd.break=pre-pivot rd.ctty=ttyS0 console=ttyS0,115200n8` 取得串口救援 shell，并进入官方 ISO stage2。生产 root/boot/EFI/home/swap 均未挂载且设为块设备只读；未格式化真实磁盘。镜像目标为独立跳板机的 `private-system-backup/cold-20261208T133949Z`。

## 返回原系统与清理

- 原内核 `4.19.90-2112.8.0.0131.oe1.aarch64`、驱动 `25.5.0.b060` 保持一致；两个设备的 hboot1a、hboot1b、hlink、hlink2 均为 `7.8.0.5.201`，回退基础值 driver/firmware 均为 0。npu-smi 的 2/5 两卡均为 Health OK。
- 当前 driver、firmware、lib/modules、boot 中 34,306 个普通文件与维护前保全包逐文件 SHA 完全一致，见 `s0-post-rescue-receipt.json`。这不是模型推理回归，也不是恢复副本启动证明。
- 原运行清单中的八个服务及 Docker 全部 active；`atk_npu_bridge`、`gyl_test` 两个常驻容器已恢复。原 ATK 一次性容器已不存在，控制器已重派新的 abs 实例；原 op22 一次性容器为 exited，未盲目重放，全部状态留档。没有删除容器、镜像或原件。
- Docker 首次启动在加载旧容器时超过默认 90 秒，系统自行终止。仅在 `/run` 下临时将启动等待改为 600 秒，按原 ExecStart 重启成功后，已删除本任务覆盖并确认恢复为 90 秒；持久配置未改。原 op22 relay 为 transient 单元，重启后消失，已按记录中的原脚本命令重新建立；其脚本没有改动。
- auditd 和 libvirt 不在维护前 running 清单中，本次正常启动仍失败：auditd 报 NOTCONFIGURED，libvirt 报 Ceph 依赖的 GLIBC 符号缺失。未将其记为恢复成功，也未改系统依赖来掩盖问题。
- 虚拟媒体会话为 0，启动覆盖为 Unspecified/Once；跳板机临时 NFS 导出已撤销，nfs-server 恢复为原来的 inactive，ISO 只读挂载已卸载。ISO、系统镜像和全部证据保留。
