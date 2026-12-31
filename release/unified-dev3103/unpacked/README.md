# DemonCATPFI · 0.5.0.dev2026123103

[黄区操作手册](MANUAL.md) · [架构与 Tensor 数据流](ARCHITECTURE_AND_41_MECHANISMS.md) · [开发指南](DEVELOPER_GUIDE.md) · [41 条机理](PRECISION_41_TAXONOMY.md) · [宿主部署](TOOLREPOSITORY.md) · [A5 范围](A5.md)

在空目录解压后，先对照交付页的 ZIP 摘要，再在本目录执行以下命令。核验器仅使用 Python 标准库。

```bash
sha256sum -c SHA256SUMS || exit 1
python -I -B reconcile.py || exit 1
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026123103-py3-none-any.whl
```

纯 Python wheel 的 SHA-256 为 `3d4e09964b2d31b4302c20ce7211e5b3398a2121abc735db315c3fe689c6032a`。构建源提交为 [`eb87f888e14761234a8eec041817c0793677b55b`](https://github.com/spike677/vllm_ascend_op_fi/commit/eb87f888e14761234a8eec041817c0793677b55b)。请在目标镜像中使用配套的 [五份正式清单](models/) 和 [宿主配置](cfe/)。静态配置包含 54 段、162 个动作。按实例导出时，第 24 行依真实采样器择一。

## 两项边界与现场核对

- **QSA 融合投影。** 当 TP 组大小与全局 KV 头数成整倍数关系时，按实际分片或复制关系核对每秩头范围。Qwen4 的 `DP1 × TP4`、2 个 KV 头应得到副本数 2，四秩分别持有头 0、0、1、1。核对主投影与索引投影的实际读边。
- **第 32 行视觉输入。** 对有限输入先在 FP32 中限幅至 `[−448, 448]`，再经 E4M3FN 转回原 dtype。非有限输入仍被拦截，权重和偏置保持不变。用同一图像检查首读者，清理后核对缓存重置与各秩卸钩。

## 验证范围

`0.5.0.dev2026123103` 在 `0.5.0.dev2026123102` 的实卡与黄区 87 正式签认基础上增量合入上述两处纯 Python 边界补丁。本版只做离线验证，未连接 124，未新增实机或设备签认。详见 [版本与证据清单](verification.json)。

| 证据 | 可复核结果 |
| --- | --- |
| 本版构建与安装 | 两次独立构建和干净克隆 pip 构建字节一致。检查 605 个 Python 源文件、38 个缺模块拒绝样例、9 组离线安装及回退。 |
| 本版离线回归 | 1,056 次测试执行，去重 1,044 项。包括 TP4 复制、非法分片、视觉限幅与非有限值、清单与文档契约。四镜像分支回放 128 项，归档输入回放 28 项。 |
| 本版 [张量回放](checks/range-replay.json) | 在 CPU 重算既有两秩视觉输入。每秩 393,216 个元素中 364,688 个相对基线变化，结果与已采窄化输入逐字节一致。 |
| `0.5.0.dev2026123102` 蓝区 | 124 的 7 个服务窗口、20 个闭环、128 次秩命中、134 次聊天 HTTP 200。原始 [启动记录](launch/) 和 [逐项记录](cycles.csv) 保留采集版本。6 组 A2/A3 无卡预检与 296 例 A5 模拟同属此基线。物理 A5 待签认。 |
| `0.5.0.dev2026123102` 黄区 87 | V4.1 融合 MegaMoE 34/34，非融合 AlltoAllV 与 MC2 通过。Muse 52 层 30/30，13/13 个全局 FIA 层命中，在线重载恢复。ToolRepository 54 段打包态实机冒烟通过。原始签认回执存于黄区隔离验收机。 |

`verification.json` 的 `totals` 只计本版。`evidence_baseline` 单列原版本、哈希和现场签认来源，`reconcile.py` 分别核对两代 wheel 与回执。服务恢复以当前实例的首读者、清理回执、各秩钩子和参数恢复为准。
