# R4 开发候选：可迁移的证据原件审查

源码提交 `6190a0047aaa6f7f4d8c8db982e13fbf0acde9b9`；实现清单 `fff2062be1aa930e66cf2069f3537acdacba3e77591bc2f59e0239c66c476906`。

相对 R3，679 个产品文件中 678 个逐字节不变，仅离线审查器 `dcatpfi_tools/service_baseline.py` 支持按原件 SHA 读取内容地址副本。不同窗口的同名文件不能混用；仍复核 SHA、完整 hidden/logits、命中指纹和收尾。Host/Worker、机制、三份 Native ELF 均不变。完整字节比较见 `release-6190a004-byte-comparison.json`。

固定镜像 CPU 640 项：638 通过，2 个既有带理由跳过；记录 `cpu-1796222775544219200.json`。三个 wheel 无设备安装通过，见 `install-6190a004-check.json`；所有安装源码均进入实现身份并核对。候选制品在 `experiments/q38_a2_full_20261201/evidence/release-6190a004-r4/`。

这不是 RF 或最终 P5。R1 原窗口不热改。下一文本修复窗口使用本候选产品，先合并 row2/row14 强制恢复，再运行原计划失败项三循环，最后验证 C 的 HTTP 隔离并结束服务；强制失败未通过前不宣称 RF。后续按照最后 RF 及部署事实完成最终复核，不因本次离线审查修复立即重跑已收尾项。
