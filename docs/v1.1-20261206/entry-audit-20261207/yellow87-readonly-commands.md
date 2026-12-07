# .87 独立只读普查执行单（kit-a4，候选工具）

本包只采元数据、真实算子事件和请求行关联，不提供故障开启接口。不安装 wheel，不替换 rc1，不修改框架、CANN 或模型。黄区在专用实例执行；物理卡、模型、TP8+EP、插件、eager、4096 长度及 max-num-seqs=1 沿用原启动原件。成员 `[0,1,2,3,4,5,6,7]` 来自此前实际 TP 组回传，本轮仍须与现场组核对。

## 取件与核验

蓝区文件：`deliveries/v11-contract-survey-20261207/readonly-kit-a4.tar.gz`。

- 压缩包 SHA256：`60f950eb139be0fdfa4192ad9b12b482c770f1a076d3da11c50fc0d6956a81e3`
- 包内 manifest SHA256：`a92abc6b2ea141e9db8b9a5a6350938c1001b7857f2ec78a868d328f9c815ddd`
- 20 个文件，独立命名空间 `dcatpfi_contract_survey`；没有 Runtime、handler、Native 库和 `demoncat_b3` 注入接口。

下面命令在黄区现有 0.30 镜像的专用容器中执行，工作目录选本轮新证据目录。`original-argv.json` 必须取自原启动记录，内容为实际 Python `-m ...` 或 `vllm serve ...` 的参数数组；不传 `bash -c` 文本。这样模型路径和推理参数不会由工具猜测。

```bash
set -euo pipefail
export PYTHONPATH=${PYTHONPATH:-}
python -P -c 'import acl; import torch_npu; print("EXISTING_CANN_ENVIRONMENT_READY")'
sha256sum readonly-kit-a4.tar.gz
tar -xzf readonly-kit-a4.tar.gz
export KIT="$PWD/readonly-kit"
sha256sum "$KIT/manifest.json"
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python -P "$KIT/check.py" | tee kit-check.json
python -P "$KIT/serve.py" --help > launcher-help.txt
```

在原服务的CANN环境已初始化的shell中执行；新shell按原启动记录初始化，不照搬蓝区CANN目录。第一条Python检查失败就保留输出并检查原容器环境，不加载模型。`check.py`会逐文件核验SHA，并检查工具导入只来自包目录、未导入`fault_injection`或`demoncat`。A2的0.26镜像无设备检查已通过；0.30启动模块迁移已按所核对的公开源码接线，.87实际导入预检和实测仍由本次完成。

## 启动差异与命令

原启动参数数组放在 `original-argv.json`；端口 19374 先确认空闲。准备工具只替换入口、监听地址/端口、Worker 扩展，其他参数逐项保留，并把差异写入 `readonly-launch.json`。不组合旧故障注入扩展。

```bash
export DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only
export DCAT_CONTRACT_SURVEY_MEMBERS='[0,1,2,3,4,5,6,7]'
unset DCAT_B3_PILOT_AUTHORITY DCAT_B3_AUTHORITY DCAT_V11_CONTRACT_AUTHORITY DCAT_B3_KV_ENGINE
python -P "$KIT/prepare-launch.py" \
  --original-argv original-argv.json --kit "$KIT" \
  --members "$DCAT_CONTRACT_SURVEY_MEMBERS" --port 19374 \
  --output readonly-launch.json > readonly-command.txt
python -P -c 'import json,subprocess,sys; sys.exit(subprocess.call(json.load(open("readonly-launch.json"))["command"]))' \
  > readonly-server.log 2>&1
```

最后一条为前台服务命令；在另一个终端做采集。无需给原服务或截图服务改入口。本工具兼容 0.26 的旧 API 模块和 0.30 的 `vllm.entrypoints.launchers.api_server.entry`，后者必须挂实际 `build_app` 的调用模块，不能只改兼容导出名。

## 采集与回传

先采纯元数据，输出目录必须是新目录：

```bash
python -P "$KIT/collect.py" --url http://127.0.0.1:19374 \
  --members "$DCAT_CONTRACT_SURVEY_MEMBERS" --output survey-metadata
```

再用原启动环境已知可正常完成的单请求原文 `request.json`。保留实际模型别名、prompt/token ID；非流式，生成数为 1、4 或 8。工具会顺序执行 warmup、baseline、带只读观测的请求、撤下观测器后的请求，不同时发批次：

```bash
python -P "$KIT/collect.py" --url http://127.0.0.1:19374 \
  --members "$DCAT_CONTRACT_SURVEY_MEMBERS" --request-json request.json \
  --output survey-request
tar -czf survey-return.tar.gz survey-metadata survey-request \
  kit-check.json launcher-help.txt original-argv.json readonly-launch.json \
  readonly-command.txt readonly-server.log
sha256sum survey-return.tar.gz
```

单次采集上限 100,000 条事件、128 MiB/rank；超预算或包装来源不明会记录失败，不放宽守卫。客户端会尝试撤下自己安装的探针；`observer_removal_unproven` 时保留原件，停止这一本次专用实例后回传。

检查 `state.json` 和 `SHA256SUMS.json`。回传实际组成员、38 契约报告、65 名状态及原因、模型能力清单、全部采集页、三个阶段响应和方法身份。`READONLY_COMPLETE` 表示采集完成，不能据此报注入成功或 L3 通过。InputBatch 行关联不能替代 MoE prepare 后的有效行、padding 或 combine 输出归属。

## 蓝区已验证的范围

ca05/A2：两个 rank 各 15,940 条事件，无截断或采集错误；4 次 compute_logits 均有实际请求→行映射，另有一次空 housekeeping execute，不算有效模型步。观测前后回答、top-5 logprob 和方法身份一致。本轮没有采完整 logits/hidden，因此不声称它们逐位相同。完整契约绑定仍为 0/38，65 名均 unknown。

kit-a4 与 ca05 实测的 kit-a2 相比，只读观测器、能力清单、契约表、收集客户端逐字节相同；kit-a3增加启动命令生成器并修正0.30 API模块选择，kit-a4仅修正状态优先级：已证不可用的单项保留原因，不被底座unknown覆盖。两者仍拒绝开启。详见同目录的字节比较和安装回执。rc1、标签和 LATEST 不变。
