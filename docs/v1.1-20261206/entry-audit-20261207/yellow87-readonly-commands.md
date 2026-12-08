# .87 独立只读普查执行单（kit-a5，待负责人转交）

本包只采元数据、真实算子事件和请求行关联，不提供故障开启接口。不安装 wheel，不替换 rc1，不修改框架、CANN 或模型。黄区在专用实例执行；物理卡、模型、TP8+EP、插件、eager、4096 长度及 max-num-seqs=1 沿用原启动原件。成员 `[0,1,2,3,4,5,6,7]` 来自此前实际 TP 组回传，本轮仍须与现场组核对。

## 取件与核验

蓝区文件：`deliveries/v11-contract-survey-20261207/readonly-kit-a5.tar.gz`。本轮仅更新执行单，kit-a5 原包字节不变；不安排注入或新契约开发。

- 压缩包 SHA256：`bffb8ccfeff7b18e76ea6533ec5f67239f01aacad71d782e5dd2ab85c8f7603d`
- 包内 manifest SHA256：`f1bf033282e1608e16506e29985696b95632071e64f293af8b62b07d7fc26947`
- 24 个归档成员，独立命名空间 `dcatpfi_contract_survey`；没有 Runtime、handler、Native 库和 `demoncat_b3` 注入接口。

下面命令在黄区现有 0.30 镜像的专用容器中执行，工作目录选本轮新证据目录。`original-argv.json` 必须取自原启动记录，内容为实际 Python `-m ...` 或 `vllm serve ...` 的参数数组；不传 `bash -c` 文本。这样模型路径和推理参数不会由工具猜测。

```bash
set -euo pipefail
export PYTHONPATH=${PYTHONPATH:-}
python -P -c 'import acl; import torch_npu; print("EXISTING_CANN_ENVIRONMENT_READY")'
printf '%s  %s\n' bffb8ccfeff7b18e76ea6533ec5f67239f01aacad71d782e5dd2ab85c8f7603d readonly-kit-a5.tar.gz | sha256sum -c -
mkdir readonly-kit
tar -xzf readonly-kit-a5.tar.gz -C readonly-kit
export KIT="$PWD/readonly-kit"
printf '%s  %s\n' f1bf033282e1608e16506e29985696b95632071e64f293af8b62b07d7fc26947 "$KIT/manifest.json" | sha256sum -c -
export PYTHONPATH="$KIT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
python -P "$KIT/check.py" | tee kit-check.json
python -P "$KIT/serve.py" --help > launcher-help.txt
```

在原服务的CANN环境已初始化的shell中执行；新shell按原启动记录初始化，不照搬蓝区CANN目录。第一条Python检查失败就保留输出并检查原容器环境，不加载模型。`check.py`会逐文件核验SHA，并检查工具导入只来自包目录、未导入`fault_injection`或`demoncat`。A2的0.26镜像无设备检查已通过；0.30启动模块迁移已按所核对的公开源码接线，.87实际导入预检和实测仍由本次完成。

## 启动差异与命令

原启动参数数组放在 `original-argv.json`；端口 19374 先确认空闲。准备工具只替换入口、监听地址/端口、Worker 扩展，其他参数逐项保留，并把差异写入 `readonly-launch.json`。不组合旧故障注入扩展。

启动前，宿主保存本次实际镜像的 `docker image inspect` 为 `image-inspect.json` 并只读映射进专用容器。在容器内设置 `MODEL` 为原启动记录中的实际模型目录，生成完整模型文件清单；输出在本轮证据目录，不写入模型目录。不要照搬 kit README 中 TP2 示例的 `[0,1]`，本轮使用核对后的实际 TP8 成员。

```bash
export DCAT_CONTRACT_SURVEY_AUTHORITY=dedicated-readonly-only
export DCAT_CONTRACT_SURVEY_MEMBERS='[0,1,2,3,4,5,6,7]'
unset DCAT_B3_PILOT_AUTHORITY DCAT_B3_AUTHORITY DCAT_V11_CONTRACT_AUTHORITY DCAT_B3_KV_ENGINE
test -n "${MODEL:?设置为原启动记录中的实际模型目录}"
python -P "$KIT/readonly_launch_identity.py" --model-dir "$MODEL" --output model-manifest.json
python -P "$KIT/prepare-launch.py" \
  --original-argv original-argv.json --kit "$KIT" \
  --members "$DCAT_CONTRACT_SURVEY_MEMBERS" --port 19374 \
  --image-inspect image-inspect.json --model-manifest model-manifest.json \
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
  readonly-command.txt readonly-server.log image-inspect.json model-manifest.json
sha256sum survey-return.tar.gz
```

单次采集上限 100,000 条事件、128 MiB/rank；超预算或包装来源不明会记录失败，不放宽守卫。客户端会尝试撤下自己安装的探针；`observer_removal_unproven` 时保留原件，停止这一本次专用实例后回传。

检查 `state.json` 和 `SHA256SUMS.json`。回传实际组成员、38 契约报告、65 名状态及原因、模型能力清单、全部采集页、三个阶段响应和方法身份。`READONLY_COMPLETE` 表示采集完成，不能据此报注入成功或 L3 通过。InputBatch 行关联不能替代 MoE prepare 后的有效行、padding 或 combine 输出归属。

## 蓝区已验证的范围

ca05/A2：两个 rank 各 15,940 条事件，无截断或采集错误；4 次 compute_logits 均有实际请求→行映射，另有一次空 housekeeping execute，不算有效模型步。观测前后回答、top-5 logprob 和方法身份一致。本轮没有采完整 logits/hidden，因此不声称它们逐位相同。完整契约绑定仍为 0/38，65 名均 unknown。

kit-a3 增加启动命令生成器并修正 0.30 API 模块选择，kit-a4 修正状态优先级；kit-a5 增加完整镜像/模型身份传递与 Worker 导入路径检查，并区分只读观测覆盖和绑定状态。不能把 ca05 的结果写成 kit-a5 在 .87 已实测。实际身份、观测和撤下后的恢复以本轮原件为准；rc1、标签和 LATEST 不变。

## 回传后的蓝区分析

原件保留在黄区；转交副本按负责人约定去除个人身份、令牌和不必要的机器地址，同时保留文件 SHA、实际组成员、运行时版本与芯片/驱动事实。原始清单与脱敏副本分开记 SHA，不修改原件后沿用旧哈希。

蓝区按 fixed_layer 输出直接复用 / 只改数据 / 改代码 / 新开发 / 不可用 / 证据不足及人工耗时，附算子可拦截性和 eager 事实。未观测到不能写成不可用，InputBatch 关联不能替代 MoE/MLA 内部语义；不把 JSON 比对自动升级为兼容或恢复结论。
