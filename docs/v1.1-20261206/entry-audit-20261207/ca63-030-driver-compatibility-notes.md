# 124 / CANN 9.2.1 兼容性检查记录

当前结论：镜像 CANN 的兼容字段包含宿主驱动版本族；实际 NPU 运行仍未验证。未升级驱动、固件，未启动 0.30 NPU 推理。

- 124：Ascend 910B4，驱动 25.5.0.b060，固件 7.8.0.5.201；驱动内部版本 V100R001C23SPC003B219。
- 目标：黄区同一 0.30 镜像，配置 ID 74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db；镜像下载完成后读取 CANN 元数据。
- vLLM Ascend 0.30 的[版本配套表](https://docs.vllm.ai/projects/ascend/en/v0.30.0/community/versioning_policy.html)列出 CANN 9.2.1。其[安装说明](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)给出的已验证栈不能直接当作旧驱动不兼容的证明。
- 官方[版本配套查询助手](https://www.hiascend.com/zh/developer/download/compatibility)可查询关系；当前获取的页面未返回目标组合的具体结果，不能记为通过。
- 官方[兼容性诊断说明](https://www.hiascend.com/doc_center/source/zh/mindcluster/2610/toolbox/toolboxug/toolboxug_0163.html)给出 `ascend-dmi -dg -i cann -p /usr/local/Ascend`。124 只找到 toolbox/6.0.RC2 与 5.0.0.3 的工具，未用旧版结果替代 CANN 9.2.1 的支持证明。

下一步：同镜像无设备检查完成后审查内置版本/安装兼容元数据。若仍无充分依据，报告缺口；0.30 + Qwen3.8 + TP2 窗口仍须负责人另行批准。ca63 的 0.26 回归照常。

## 精确镜像内元数据（已取得）

`/usr/local/Ascend/cann-9.2.1/aarch64-linux/ascend_toolkit_install.info` 与 `ascend_ops_install.info` 均为 9.2.1，内部版本 `V100R001C12SPC002B201`，`compatible_version` 均含 `[V100R001C23]`。宿主驱动内部版本为 `V100R001C23SPC003B219`；固件 7.8.0.5.201 在驱动声明的 `[7.0.0,8.9.9]` 范围内。

这支持提出有界 0.30 运行验证方案；不等于已经证明所有算子/模型可运行。首次无设备导入缺少 libascend_hal；补挂只读真实驱动库后，runner 导入在 Triton 的 SoC 查询处因未挂设备而停止。没有放开设备或修改库来制造成功。

原件：`ca63-030-preflight-raw-sha256.json` 指向的 `cann-version-files.txt`；宿主驱动原文保存在 `v030-interface-probe/driver-version.info`，其摘要随接口补查回执登记。
