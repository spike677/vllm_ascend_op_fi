# 黄区注意：CANN 的 overlay 映射身份与只读挂载

套件第一次蓝区实跑在 Native configure 阶段被两个 rank 拒绝：`PRODUCT_NATIVE_LOADED_CANN91_UNPROVEN:libascendcl.so`。不是库 SHA 不同，也不是注入数值错误；当时尚未进入 T3 注入测试。失败原件保留，CFE 已恢复，窗口已关闭并撤销隔离。

## 为什么 P5-B 正式验证没有报这个错误

已读实际启动原件 `/home/dcat-q38-full-20261201/p1-1796272058178677907/cross_text/exit.json`，并与套件 r2 的 Docker 命令比较。两者均只读挂载驱动和 DCMI，CANN 运行库直接来自镜像 overlay；P5-B 另挂载注入 Native 库目录。**P5-B 并没有对 libascendcl.so、libruntime.so 使用不同的 CANN 文件挂载。**

真正差别是产品准入路径。P5-B 源码 `11d37e51` 的 `validate_blue_native_worker` 对蓝区 A2 核对 SoC/TP、Toolkit 9.1 和已审查 Native SHA；严格的映射身份检查在 `if yellow` 分支。P5-B.1 新增逐项环境准入，技术审查通过的 A2 也进入实际已加载 CANN 的映射检查（变量名 `unverified_a2`，条件并不只限最终环境标签为 UNVERIFIED）。此次套件在 P5-B.1 中配置 Native 三项，于是执行了此前蓝区路径未覆盖的检查。

这不说明 P5-B 通过了 maps/stat 检查，也不能将旧正式结果当作这项新检查的证据。B.1 前一轮三项演示没有配置 Native 三项，因此没有触发此次 configure 拒绝。

## r3 的处理和不变部分

工具从**同一个固定 image ID**读取两份库的真实路径、大小和 SHA，复制到本次窗口的 `mapped-runtime/`，再次验证 SHA，再只读挂回容器原始路径。Docker 运行模型时也使用同一 image ID，避免镜像标签在两步之间变化。可信初始化只加载库，不调用任何 Native 注入开关。

无设备实测对比：直接 overlay 读取时两份库为 `MAPPED_FILE_IDENTITY_CHANGED`；相同字节只读挂回后均为 `MAPPED_FILE_VERIFIED`，且均为 `PATH_LINKED_TO_INSTALLATION`。来源与原件 SHA 见同目录 `overlay-comparison.json`。容器仍使用原 CANN 9.1 元数据，产品的真实映射、单一安装和版本检查未放宽。

产品 wheel、机制源码、故障参数、`libdcat_postwrite.so` 及 HCCL 注入库的内容均未改变。因此此处理不修改注入算法、目标选择或恢复协议；它修正的是文件映射身份的可核验性。文件 inode、映射地址或加载耗时可以不同，不能据此承诺性能相同；套件效果、关闭恢复和资源清零仍须实跑通过，不能只凭相同 SHA 标为通过。

## 黄区执行要求

- 使用套件自己的 `start_service.sh`，保留 `mapped-runtime/manifest.json` 和原始复制/校验日志。
- 不从宿主其他 CANN 版本借库，不把宿主 Toolkit 整体覆盖进容器，不手工填映射证据。
- 版本、ABI、映射或 SHA 不一致时停止该项，回报结构化拒绝；不要删门禁，也不要改产品文件。
- 蓝区测试 dcat、venv、socket 与冻结演示目录完全分开。套件回滚恢复 CFE，不修改截图版本；每轮结束和明早启动演示前都重新核对截图冻结 SHA。
