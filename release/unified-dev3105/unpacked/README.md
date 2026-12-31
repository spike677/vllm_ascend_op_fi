# DemonCATPFI · 0.5.0.dev2026123105

[黄区操作手册](MANUAL.md) · [架构与 Tensor 数据流](ARCHITECTURE_AND_41_MECHANISMS.md) · [开发指南](DEVELOPER_GUIDE.md) · [41 条机理](PRECISION_41_TAXONOMY.md) · [宿主部署](TOOLREPOSITORY.md) · [A5 范围](A5.md)

在空目录解压后，先对照交付页的 ZIP 摘要，再在本目录执行以下命令。核验器仅使用 Python 标准库。

```bash
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl
```

纯 Python wheel 的 SHA-256 为 `4fe21704d6ead756e60626dc82f4b175e363747f3e47a8d02db3ed5b30a2a5a8`。构建源提交为 [`d68098b62d3c8d753e997747872a54d47707bd90`](https://github.com/spike677/vllm_ascend_op_fi/commit/d68098b62d3c8d753e997747872a54d47707bd90)。请在目标镜像中使用配套的 [五份正式清单](models/) 和 [宿主配置](cfe/)。静态配置包含 54 段、162 个动作。按实例导出时，第 24 行依真实采样器择一。

## 启动配置与两种入口

`accuracy_injection_precision.json` 的 `permit` 可写一条、按需子集或全部 46 个精准规范名。可同时列出 `sampling.repeat_counter` 和 `sampling.exponential_noise`。请从 `cfe/pfi_aliases.json` 中选择 `line=precision` 的 `canonical` 字段。未知拼写抛出 `PRECISION_PERMIT_NAME`。控制器只为本实例适用、当前获批并且全秩见证齐备的目标签发 `permit.json`。仅授权另一采样器不会隐式授权实测分支。

- 用 `dcat list`、`dcatpfi-registry list` 或 `export-cfe --paired-field` 查看实例候选。静态 `export-cfe --format sibling` 提供全部 54 个宿主段与 162 个动作。
- 使用 `show` 查看不适用项的 `supported=false` 和 `reason`。启用不适用项返回 `SERVICE_ITEM_INAPPLICABLE`。对没有匹配活动项的普通名称执行查询或清理，返回 `B3_NAMED_ACTIVE_RECIPE_MISMATCH`。
- 显式选择另一采样器时，`SERVICE_SAMPLER_MISMATCH` 会给出 `applicable_command`。上述拒绝均为 `RC=4` 且 `state_unchanged=true`。请保留标准输出中的 `JSON_FILE` 回执。

- 配置省略 `model_sha256` 时按清单文件原始字节计算，提供时须匹配。原生服务保留业务中间件并只注册一次控制中间件。启动时自动把当前用户拥有的控制目录收紧到 `0700`。仅在旧租约空闲且套接字确认无监听时清理残留。活跃租约和监听均受保护。
- 本地只读请求传输失败或变更在发送完成前失败，回执为 `RC=4`、`state_unchanged=true`。变更发送完成后丢失有效回包返回 `RC=5`、`status_unknown=true`。两类均附 `control_transport_error=true`。遇到状态不明时，先用同一实例的 `status` 核查。

## V4.1 的有效行与物理行

满足 `0 < valid_rows ≤ physical_rows` 时，按请求的 `spans` 标识业务行。第 26 行只改写有效前缀，残差尾部按位保留。第 38 行在私有发送缓冲中做 INT8 往返，单列有效行与尾行变化，只有有效行变化才算命中。第 39 行把全 K 抵消向量放到有效行，私有左操作数的填充行清零。停注后按秩核对原始字节与挂钩数。

[合成多秩验证](checks/padded-domains.json) 在 CPU 串行模拟两个 DP 组、各四个 TP 秩和对端参与。物理行取 4 至 16，有效行取 1 至 5 且不超过物理行。每项 64 组形状 × 8 个秩，共 1,536 次命中、消费和恢复检查。卸钩后原始字节差异为零。黄区 87 反馈的前版全量结果为 51/54。请在原非融合双前端环境复验这三个算子及未配置服务时的旧命令查询。本版未执行 NPU 推理。

## 可复核结果

在 `0.5.0.dev2026123104` 基础上完成两次独立构建和干净克隆 pip 构建，三份 wheel 字节一致。范围包括 605 个 Python 源文件、38 个缺模块拒绝样例、11 组安装升级回退、[离线测试](checks/cpu.json) 及补充组。共执行 1,121 次测试，去重 1,109 项。另有四镜像 128 项、归档 28 项回放。

[五清单命令矩阵](checks/command-matrix.json) 使用安装后的 CLI 入口和合成空闲只读控制器，逐清单核对 46 个规范名、46 个宿主短名、采样兼容名与 7 个旧名。100 个名称 × 两个入口 × 四个动作 × 五份清单，共 4,000 条回执。该检查验证名称、适用性与拒绝语义，不计为推理命中。[Linux 本地控制](checks/linux-edges.json) 包含 12 项检查和 14 条旧命令未配置服务的查询回执，覆盖强杀后原目录重启、活跃主控保护、目录权限及传输分级。

[双入口回放](checks/command-replay.json) 使用 Linux 安装后的两个 CLI、宿主 CFE 字面参数、`0600` Unix 套接字及同版 CPU 控制器。两秩启动见证、选点和状态为合成输入。40 次操作均生成 JSON 回执。`q4_bf16` 全量授权示例中 32 项具备见证。`v41` 只授权指数噪声且实测分支回放为 `kernel_override` 时，配置通过，采样授权为零。回放未执行宿主 ELF 或真实推理。

本版未连接或占用 124，未新增实卡签认。[验证清单](verification.json) 的 `totals` 只计本版，`parent_release` 标明直接基线，`evidence_baseline` 单列 `0.5.0.dev2026123102` 的实测与模拟证据。原始证据中的版本号、启动参数和摘要保持采集时原值。

| 基线来源 | 结果 |
| --- | --- |
| 蓝区 124 | 7 个服务窗口、20 个闭环、128 次秩命中、134 次聊天 HTTP 200。[启动记录](launch/) 与 [闭环记录](cycles.csv) 保留原签发版本。 |
| 黄区 87 正式签认 | V4.1 融合 MegaMoE 34/34，非融合 AlltoAllV 和 MC2 均通过。Muse 52 层 30/30、全局 FIA 13/13 及在线重载通过。ToolRepository 打包态实机冒烟通过。原始回执在黄区隔离验收机。 |
| 无卡及模拟 | 6 组 A2/A3 镜像预检与 296 例 A5 模拟。物理 A5 待真机签认。 |
