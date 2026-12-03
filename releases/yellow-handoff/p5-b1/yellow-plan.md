# 黄区 `.86` 接入验证方案（蓝区 P5-B.1）

（2026-12-03 晚已发送黄区的原文存档；蓝区交接套件按本文第 4 节的测试表实现）

## 1. 等待和获取
- 仓库：`https://github.com/spike677/vllm_ascend_op_fi`，分支 `codex/blue-q38-a2-full-20261201`
- **只看这一个文件**：`releases/yellow-handoff/LATEST.json`
  - `status` 是 `NOT_READY`：继续等；
  - `status` 是 `READY`：按其中的 `zip_path`、`kit_path` 取包，核对 `zip_sha256` 和 `kit_sha256` 后开始。
- 以后蓝区出新版本（例如 P5-B.2），也只更新这个文件，`notes` 里会写明变化。

## 2. 范围和约束
- 机器 `.86`，使用 **0–3 号卡**。第一轮只用 **0、1 号卡跑 TP2**；2、3 号卡只在最后的 TP4 只读探查（T10）使用。
- 容器用 **0.26**（`quay.io/ascend/vllm-ascend:v0.26.0rc1_middleware`，CANN 9.1.0）；0.30 这一轮不测。
- 全程**不接用户流量**，不改动正在运行的其他服务；`/usr/local/bin/dcat`（新版开源 dcat）不动。
- 黄区环境（910B3、驱动 26.1.0、固件 9.0.0.6.200、模型量化制品 SHA 不同）会显示为**"未验证环境"**：照常可以注入，但不授予正式资格。效果数值不要求和蓝区一致。

## 3. 准备
1. 解压主包，执行 `sha256sum -c SHA256SUMS` 和 `python verify_delivery.py`，都应通过。
2. 打开套件里的 `yellow-86.env`，核对模型路径、镜像、卡号、dcat 目录、端口、输出目录；按 `.86` 实际情况修改。
3. 宿主机执行 `host_setup.sh`：核对补丁后 dcat 的 SHA（`8a4d7145…`）；**备份原 `cfe.cnf`**；检查并追加蓝区 section；建 Python 3.10 以上的环境；放好 `dcatpfi-registry` 包装脚本。保存脚本输出。
4. 执行 `start_service.sh`：在 0.26 容器里安装 wheel、完成可信初始化、生成 census、启动 vLLM（TP2，0、1 号卡）和参考宿主。等它输出 socket 路径和"服务就绪"。

## 4. 测试（按顺序执行；任何一步不通过就停下，直接回报）
可以用 `run_all.sh` 一次跑完，也可以逐个执行。所有 dcat 命令都用绝对路径：`/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat "<命令>"`。

| 步骤 | 脚本 | 内容 | 通过标准 |
|---|---|---|---|
| T0 | `run_T0.sh` | 记录环境：`npu-smi info`、镜像 ID、容器内各软件版本、模型三个文件的 SHA | 原文保存 |
| T1 | `run_T1.sh` | 无会话命令和负例 | `show` 返回 0；未知机制返回 4；带参数返回 2 |
| T2 | `run_T2.sh` | 连接会话：`list fault`，逐项 `show` | 会话头显示已连接、`PRODUCT_REGISTERED`、`UNVERIFIED_ENVIRONMENT`；生成 49 项"可用 / 不适用"及原因的表，和 `expected/` 的预判表对照 |
| T3 | `run_T3.sh` | 公共类 `18.variance_under4`：show → 基线请求 → inject → 故障请求 → query → clean → 健康请求 → audit | 出现效果（回答异常或数值变化）；clean 返回 0；健康回答与基线一致；资源为 0 |
| T4 | `run_T4.sh` | 持久类 row14 的一个变体，流程同 T3 | 同 T3，且 clean 独立完成 |
| T5 | `run_T5.sh` | 外部类 `external.module_input_gain`，流程同 T3 | 同 T3 |
| T6 | `run_T6.sh` | 负例：重复 inject、重复 clean、未知机制、带参数、开启一个"不适用"的机制 | 分别返回 4、4、4、2，以及明确的"不适用"提示 |
| T7 | `run_T7.sh` | 18 连续 30 个请求后 query 和 clean | query 回包几 KB；clean 成功；审计归零 |
| T8（可选） | `run_T8.sh` | 测量工具对 18 测原 4 题 | 只记录 ΔNLL、PPL 比值等数值 |
| T9（可选） | `run_T9.sh` | T2 中所有"可用"的项各跑一次 | 每项记录效果、恢复结果、耗时 |
| T10（最后） | `run_T10.sh` | 停掉 TP2 服务，用 0–3 号卡按 **TP4** 启动，**只执行 `list fault` 和 `show`，不注入** | 记录能否启动，以及每项是否适用和原因。蓝区 P5-B.2 发布前，P5-B.1 可能在启动时就拒绝 TP4，**这也是有效结果**，照实记录 |

## 5. 回报（文字）
- 把 `yellow-report-<时间>.txt` 全文贴回来；
- 不通过的步骤，附上原始报错和返回码；
- 原始输出和证据留在黄区本地（报告里有 SHA），蓝区需要时再单独要。

## 6. 结束和回滚
- 测试完执行 `rollback.sh`：停服务；从备份恢复原 `cfe.cnf`（核对 SHA 回到 `5251e0ca…`）；按需删除 venv 和包装脚本。
- 如果要保留接入状态做后续测试，可以不恢复 `cfe.cnf`，但要在回报里说明。

## 7. 不要做的事
- 不要把 wheel 装进正在服务用户的推理容器；
- 不要手工改 `cfe.cnf` 里蓝区的 section 或机制名；
- 不要在采集（msprobe 等）开着的时候执行 inject 或 clean；
- TP4 这一轮只做只读探查，不注入。
