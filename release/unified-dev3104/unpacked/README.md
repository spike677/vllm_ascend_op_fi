# DemonCATPFI · 0.5.0.dev2026123104

[黄区操作手册](MANUAL.md) · [架构与 Tensor 数据流](ARCHITECTURE_AND_41_MECHANISMS.md) · [开发指南](DEVELOPER_GUIDE.md) · [41 条机理](PRECISION_41_TAXONOMY.md) · [宿主部署](TOOLREPOSITORY.md) · [A5 范围](A5.md)

在空目录解压后，先对照交付页的 ZIP 摘要，再在本目录执行以下命令。核验器仅使用 Python 标准库。

```bash
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026123104-py3-none-any.whl
```

纯 Python wheel 的 SHA-256 为 `80e7e146a0681462611144ef76a6f2629b1fcfbdc06438d3a9d4f00f3b3d96c0`。构建源提交为 [`cae5795d65ee074644127aa1584cf03f58653882`](https://github.com/spike677/vllm_ascend_op_fi/commit/cae5795d65ee074644127aa1584cf03f58653882)。请在目标镜像中使用配套的 [五份正式清单](models/) 和 [宿主配置](cfe/)。静态配置包含 54 段、162 个动作。按实例导出时，第 24 行依真实采样器择一。

## 启动配置与两种入口

`accuracy_injection_precision.json` 的 `permit` 可写一条、按需子集或全部 46 个精准规范名。可同时列出 `sampling.repeat_counter` 和 `sampling.exponential_noise`。请从 `cfe/pfi_aliases.json` 中选择 `line=precision` 的 `canonical` 字段。未知拼写抛出 `PRECISION_PERMIT_NAME`。控制器只为本实例适用、当前获批并且全秩见证齐备的目标签发 `permit.json`。仅授权另一采样器不会隐式授权实测分支。

- 用 `dcat list`、`dcatpfi-registry list` 或 `export-cfe --paired-field` 查看实例候选。静态 `export-cfe --format sibling` 提供全部 54 个宿主段与 162 个动作。
- 使用 `show` 查看不适用项的 `supported=false` 和 `reason`。启用不适用项返回 `SERVICE_ITEM_INAPPLICABLE`。对没有匹配活动项的普通名称执行查询或清理，返回 `B3_NAMED_ACTIVE_RECIPE_MISMATCH`。
- 显式选择另一采样器时，`SERVICE_SAMPLER_MISMATCH` 会给出 `applicable_command`。上述拒绝均为 `RC=4` 且 `state_unchanged=true`。请保留标准输出中的 `JSON_FILE` 回执。

## 可复核结果

本版在 `0.5.0.dev2026123103` 上调整启动授权和客户端控制路径。两次独立构建和干净克隆 pip 构建一致。验证范围包括 605 个 Python 源文件、38 个缺模块拒绝样例、10 组安装升级回退、五份模型清单和 [离线测试](checks/cpu.json) 及补充组。共执行 1,074 次测试，去重 1,062 项，其中命令与采样专项 18 项。另有四镜像 128 项、归档 28 项回放。

[双入口回放](checks/command-replay.json) 使用 Linux 安装后的两个 CLI、宿主 CFE 字面参数、`0600` Unix 套接字及同版 CPU 控制器。两秩启动见证、选点和状态为合成输入。40 次操作均生成 JSON 回执。`q4_bf16` 全量授权示例中 32 项具备见证。`v41` 只授权指数噪声且实测分支回放为 `kernel_override` 时，配置通过，采样授权为零。回放未执行宿主 ELF 或真实推理。

本版未连接或占用 124，未新增实卡签认。[验证清单](verification.json) 的 `totals` 只计本版，`parent_release` 标明直接基线，`evidence_baseline` 单列 `0.5.0.dev2026123102` 的实测与模拟证据。原始证据中的版本号、启动参数和摘要保持采集时原值。

| 基线来源 | 结果 |
| --- | --- |
| 蓝区 124 | 7 个服务窗口、20 个闭环、128 次秩命中、134 次聊天 HTTP 200。[启动记录](launch/) 与 [闭环记录](cycles.csv) 保留原签发版本。 |
| 黄区 87 正式签认 | V4.1 融合 MegaMoE 34/34，非融合 AlltoAllV 和 MC2 均通过。Muse 52 层 30/30、全局 FIA 13/13 及在线重载通过。ToolRepository 打包态实机冒烟通过。原始回执在黄区隔离验收机。 |
| 无卡及模拟 | 6 组 A2/A3 镜像预检与 296 例 A5 模拟。物理 A5 待真机签认。 |
