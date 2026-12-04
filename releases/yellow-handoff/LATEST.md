# 最新黄区交付：P5-B.1-r2

状态：READY。

# B.1-r2 接入材料

先校验主包 ZIP 与 manifest，再解压本材料。使用 tools/host_setup.sh 重新开始，完整启动命令见 startup-and-operation.md 和 manual/；不再使用 r1 的 kit_extension.py 或旧 start_service.sh。重点核对现场 ELF 的 T1/T2：旧重复 CFE 能否列出和按名调用。工具只提供配置、安装与回滚，不自动启动截图服务。测试验收环境的证据不能冒充现场 ELF 或 A3 资格。

本材料是 r2 的显式接入步骤，未把旧版 T0–T10 自动脚本复制为新版本。各步骤对应关系见 yellow-r2-migration.md。主包包含逐行 demo.sh、图片、请求样例、报告和原件索引。

发行标签：`blue-q38-a2-v1-p5-b1-20261204-r2`。发行提交：`118b9c01200a50d334a87f016599b9c2d0019c42`。

主包 SHA256：`643cf3cb1ed6cca9e083d33d612ecfcbf6db2383988a4c9b97ec8b0555d2d7c5`。manifest SHA256：`8597d087bd810bfa4392c87032e97dd22761c42cbf5c6cf962ce0cbc3a52df54`。

升级后 B.2/v1.1 不包含在本次包内，TP4 不新增资格，msprobe 共存未验证。截图在测试验收环境完成，现场仅按自己的合入和验收流程处理。

套件 SHA256：`23d177ac43b7cefdf22a15e58704dbd93287742688008bee5663576a437b56ec`。

详细索引：[HANDOFF-INDEX.json](p5-b1-r2/HANDOFF-INDEX.json)。截图启动仍需负责人确认。

截图命令以 manual/ 的标准 JSON curl 为准；不使用自动 demo.sh 的 text/plain。先读 r2-use-constraints.md；第23/39行效果及代理口径见 r2-report-boundaries.md。v1.1 仅为计划；并发后果验证须等全部截图完成，另开实例。

## 手动启动勘误与实跑

[r2启动补充](p5-b1-r2-startup-20261204/README.md)：完整手动链已验证，23机制AVAILABLE、两rank初始审计归零，服务留给负责人截图。已发布ZIP不变；启动文档以本补充为准，黄区从r2 host_setup.sh重新开始。
