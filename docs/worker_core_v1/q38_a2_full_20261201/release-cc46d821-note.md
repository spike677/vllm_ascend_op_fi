# R3 开发候选：请求断连保护

源码提交 `cc46d82189ecda896851cdc2f965b9e10a305644`；实现清单 `17d1d45d96af16bb722937db77193f3644947ece7b99be2c39f074bfd18b9ea4`。

相对 R2，679 个产品文件中 678 个逐字节不变，仅 `persistent_product_host.py` 改动；三个 Native ELF 不变。记录见 `release-cc46d821-byte-comparison.json`。参数在进入后端前被拒绝不触发 C；请求已提交后断连，必须有本次标准恢复证明，否则保持 C。历史 B 和后续状态查询不能解除这次隔离。

固定镜像完整 CPU：634 项，632 通过、2 个既有带理由跳过；`cpu-1796220784482365400.json`，SHA256 `02220658cf5adcf6f2fa2ac49c56f5d7673d93bf1c22d2b1f2a66df94e6626a9`。源码清单逐字节对齐。

三个 wheel 无设备安装通过，476 个安装源码文件核对，14 个持久 provider 独立导入；`install-cc46d821-check.json`。候选路径为 `experiments/q38_a2_full_20261201/evidence/release-cc46d821-r3/`。

这是开发候选，不是 RF。R1 正式窗口继续使用其原快照。下一既有修复窗口接入强制失败和 row24 三循环，完成 A2 证据后再判断 RF 候选。未证明的模型/通信边界仍按 C，不能将 CPU 通过替代实际服务隔离验证。P5 最终按最后 RF 和生效任务中的等价链收口。
