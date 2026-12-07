# 只读契约离线评估与 kit-a5

2026-12-07，开发分支 `codex/blue-v11-contracts-20261207`。不修改 rc1、标签或 LATEST。

## 已完成与等待项

ca05 原件自测完成：38 项中 9 项的已观测字段一致、29 项本次未走到。C01/C02 在两个 rank 各覆盖 321 个实际目标，数值消费者和有效行检查通过；预测可进入现场绑定验证的 13 个名字，与 ca18 实际完成故障回归的 13 个名字一致。其余契约只读证据未覆盖的写入、恢复及控制义务明确列为缺件。报告没有生成绑定或资格。

黄区 .86 当前只收到文字回执，原件包待负责人安排传入。不能把 ca05 自测当作 0.30 的评估结果。config.json 一致仅证明配置相同，完整模型身份须再核对权重和全部文件清单。

- survey-return.tar.gz：`63338394f81143f7fc70e04ea7c8b57954b8ab5617fa24399cfd3c11a9a2de7e`
- survey-supporting-evidence.tar.gz：`a036259fbe6930463df231d264a07ec7d841270a6d2db366dd6d0b3b57c12b77`

## 离线工具

工具 `tools/assess_contract_survey.py` 检查原件清单、每页 SHA、rank 集合和模块身份；按完整 schema、实际请求有效行和数值读取关联对照。输出逐契约“一致 / 有差异 / 未走到”，`compared_fields` 明确比较范围，`missing_evidence` 列出尚缺的现场义务。一般算子 schema 一致不等于完整参数或消费/恢复契约成立。C01/C02 另做全部目标的实际数据流检查。

```bash
python tools/assess_contract_survey.py \
  --reference /evidence/ca05-readonly-w05 \
  --input /evidence/yellow86/round1 \
  --binding-summary /evidence/ca18-module-w14/baseline-capture-summary.json \
  --output /evidence/yellow86-observation-review.json
```

单轮压缩包可用 `--input file.tar.gz --archive-sha256 <负责人提供的SHA>`。若回传包含两轮，先校验整包 SHA，再分别对两个采集目录执行，不混合不同进程或两次请求的事件。软件栈变化导致的新 schema、模块类型差异和未覆盖的目标均逐项列出；不自动授权注入。

## kit-a5 取件

路径：`deliveries/v11-contract-survey-20261207/readonly-kit-a5.tar.gz`。

- 压缩包 SHA256：`bffb8ccfeff7b18e76ea6533ec5f67239f01aacad71d782e5dd2ab85c8f7603d`
- 包内 manifest SHA256：`f1bf033282e1608e16506e29985696b95632071e64f293af8b62b07d7fc26947`
- 22 个文件；无设备镜像中父进程及新 Python 子进程独立导入和逐文件 SHA 自检通过。

解压后按 README.md 准备真实 image inspect 和完整模型清单，执行 prepare-launch.py 输出的整条 env 命令，Worker 自动继承 kit 路径和既有 CANN Python 路径。没有重新跑一个 A2 模型窗口；本次改动是启动工具、身份记录和报告，观测器本身未改。容器设备可从 0 重新编号，TP 成员须由实际运行时读取。

下一轮 .86 的故障绑定计划见 `yellow86-live-binding-plan.md`，仅供负责人审阅，尚未发送或执行。
