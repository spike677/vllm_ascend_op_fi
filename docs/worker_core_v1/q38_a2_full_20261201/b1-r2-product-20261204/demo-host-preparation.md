# 新冻结基线的演示宿主准备

只有负责人确认开始截图后才执行本页。此处使用独立的 r2 路径，不修改 r1 截图目录、venv、CFE 或 ZIP。正式现场继续使用自己的 dcat ELF；以下模拟器仅供测试验收环境演示，命令语法相同，不据此宣称现场 ELF 已实测。

先核对交付索引的 ZIP、manifest 和新 demo-freeze 的全部文件 SHA，再将发行目录解压到 `/opt/dcatpfi-r2/release`。只允许新目录：

```sh
test ! -e /opt/tool_0113_r2/dcat
mkdir -p /opt/tool_0113_r2/dcat
install -m 755 /opt/dcatpfi-r2/release/host-entry/dcat /opt/tool_0113_r2/dcat/dcat
install -m 644 /dev/null /opt/tool_0113_r2/dcat/cfe.cnf
```

使用本版 `host_setup.sh`，`--dcat-dir` 填 `/opt/tool_0113_r2/dcat`，`--dcat-sha256` 使用新冻结清单中的模拟器 SHA，`--venv` 为 `/opt/dcatpfi-r2/venv`，`--record` 为新的 `/opt/dcatpfi-r2/install-record`。安装器备份空 CFE，再按原字节追加完整 registered section；不要先复制已经包含这些 section 的 CFE 后再次追加。

后续按 `startup-and-operation.md` 与五种 profile 的完整启动命令执行。所有 dcat 命令都可以使用绝对路径 `/opt/tool_0113_r2/dcat/dcat`，无需为每行 source 文件。效果工具使用 `/opt/dcatpfi-r2/venv/bin/dcatpfi-effect`；CFE 查找包装入口所需的 PATH 只在宿主安装/启动环境设置一次，不承载 socket、身份或准入。

每个 profile 先核对实际 census、ready.json 与固定索引，再逐行执行。结束时 clean、两 rank 审计归零、停止宿主和 API server，并核对冻结文件 SHA。出现 recovery_required 时隔离该服务，保留原件，按失败恢复说明处理；不能因准备截图而强行清状态。


负责人最新口径：截图只用 manual/ 中标准 JSON curl；不要调用仍使用 text/plain 的自动演练 demo.sh 作为截图流程。详见 r2-use-constraints.md、r2-report-boundaries.md。产品代码及已运行原件保持不变。
