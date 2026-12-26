# DemonCATPFI 通用现象黄区复验候选

版本为 `0.5.0.dev2026122504`。产品源码基线为 `ae1cf2498`，开发版号是本次唯一的打包输入变更。仅在授权的隔离推理实例复验。包内不含模型权重、测试环境凭据、服务端私有日志或精准线 Batch 1 重构。

## 校验与安装

解压后在根目录执行。用已安装对应 vLLM、vLLM Ascend、Torch 及模型依赖的独立环境，服务端各 Worker 和控制端使用同一 wheel。

```sh
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps ./demoncatpfi-0.5.0.dev2026122504-py3-none-any.whl
python -c "from dcatpfi_tools.service_install import installed_files; print(installed_files()['version'])"
```

- [复验指南](YELLOW.md) 覆盖最小配置、双入口、7 项有限故障、投机禁用 NaN、单 API 多 DP 回执归档和恢复检查。
- [蓝区结果](BLUE.md) 记录该 wheel 的实测范围、计数和限制。蓝区验收不能替代目标镜像、模型、拓扑及现场控制程序的确认。
- [离库结果](checks/cpu.json) 和 [摘要清单](SHA256SUMS) 可供逐项复核。离线核验使用包内 `tools/effect_receipts.py`。

## 退出和回退

先在原控制端完成 clean、停注查询和全员回执核验。排空并停止专用服务后，再在各独立环境执行 `python -m pip uninstall -y demoncatpfi`。如需回退，使用已另行校验的原安装包离线重装，然后重新启动服务并复核版本。不得通过删回执、改安装目录文件或强制覆盖一个运行中的实例绕过核验。
