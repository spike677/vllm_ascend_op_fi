# B.3 使用说明（开发候选草稿）

当前未冻结、未取得正式资格，不能直接替换 B.2 截图服务。通过项和候选身份以 [任务表](b3-tasks.md)、[状态文件](pilot-state.json) 为准。

## 模式与实例

服务启动时固定 `DCAT_B3_MODE=daily` 或 `acceptance`，默认 daily，所有 rank 必须一致。切换模式须先 clean、全 rank 审计归零，再停止专用服务并重启。

| 模式 | 用途 | 取证 |
|---|---|---|
| daily | 日常注入、效果与速度检查 | 设备计数、实际消费者；独立测量开启后采集完整 logits，不授予资格 |
| acceptance | 新配方验收 | 同一故障实现，加独立参考、八项计数、真实读写和恢复证明；身份、负例、效果及审计审查通过后才能生成新 L3 |

候选实例要求 `DCAT_B3_AUTHORITY=dedicated-candidate`；验收还要求 `DCAT_B3_ACCEPTANCE_AUTHORITY=evidence-only`。它们是候选启动约束，不是正式登记凭据。

本轮环境为 A2、vLLM-Ascend 0.26、Qwen3.8 W8A8、TP2、eager、正常 8192 容量配置，模型只读、前缀缓存关闭。视觉实例加载视觉塔，B8 另设 8 个并发请求。256 分段冷启动的环境问题见开发报告 2.2。

TP≠2 时，复制型、行切分和列切分类显示“当前 TP 组合未验证”并允许开启；词表、KV 归属、通信和批内共享类别保持不适用。蓝区仅做 4-rank CPU 模拟和 TP2 实机，不声称 TP4 实测通过。

## 命令顺序

用户继续使用 `dcat "动词 机制名"`，但 B.3 改用新名。下例要求专用 CFE 已路由到 `dcatpfi-b3-registry`；当前候选也提供直接入口 `dcat-b3`，不覆盖原 B.2 包装脚本。

```sh
export DCAT_B3_URL=http://127.0.0.1:18949
dcat "list"
dcat "show b3.row18.norm_output"
# 保留未注入的原请求、原响应，再开启。
dcat "inject b3.row18.norm_output"
# 发送本组已审的业务请求。
dcat "query b3.row18.norm_output"
dcat "clean b3.row18.norm_output"
# 重发与基线完全相同的请求，核对恢复。
```

list 分开列出 47 个库配方和 20 项通用能力。show 显示名称、作用、实际位置和状态。终端末行是“详情：路径”，脚本保留 `JSON_FILE=路径`；完整 rank、owner、代际、配方及计数在原件中。

49 条 B.2 映射去重为 47 个新配方，见 [新旧名对照](name-migration.md)。旧名不是静默别名，旧资格不授予新配方。

## 独立测量

业务效果使用 4/8 token、seed 42 的短请求，常规温度为 0；采样噪声配方另用审定的非零温度。无需设置 logprobs。可归因的非有限 logits 返回 `NONFINITE_RESULT`，不生成虚假的文本或有限概率。

普通文本配方的原 4 题测量示例：

```sh
OUT=/path/to/a/new/measurement-session
mkdir -p "$OUT"
NAME=b3.row18.norm_output
dcatpfi-b3-effect baseline "$NAME" --suite validation4 --output "$OUT/baseline.json"
dcat "inject $NAME"
dcatpfi-b3-effect measure "$NAME" --suite validation4 --output "$OUT/fault.json"
dcat "clean $NAME"
dcatpfi-b3-effect report "$NAME" --suite validation4 --output "$OUT/report.json"
```

三阶段使用同一新目录、同一实例。baseline 保存答案 token 和前缀，measure 按相同前缀评分，report 发恢复请求并逐位核对完整 logits。工具报告完成题数，阶段结束关闭测量；不会代替用户 inject 或 clean。NLL/PPL 不替代本轮“短回答变化或可归因非有限值”的效果门槛。

validation4 不替代特殊组请求：B8 要真实合批，第 6 行要跨 4096，跨块 KV 要跨实际块边界，视觉要有图片，采样噪声要非零温度。它们使用对应组执行器，不能以普通短题“测量完成”宣称特殊条件已触发。

完整 logits 测量增加耗时。无测量的日常速度与测量开启速度分列；任务表多数 token/s 包含完整 logits 采集，不是最终日常性能承诺。

## 恢复与异常

激活和权重作用于同批请求，日常按调度帧计数；KV 和按请求持久写入遇到多请求帧时跳过并记录原因。持久快照上限 1 GiB/rank，KV 只备份新写槽位。持久启停在控制边界排空读取并暂停调度，不在测量中切换故障。

- exit 0：操作完成；clean 成功不代替另行执行的恢复推理。
- exit 4：契约拒绝。全部 rank 未改动或恢复已证实后服务可继续；不接管原 owner。
- exit 5 或 `recovery_required=true`：查看原因及各 rank 审计。未知状态隔离服务，普通请求被入口拒绝；无法合法返回的模型步错误可能使引擎退出，需保留原件并重启专用实例。重启不算 clean 成功。

卡死队列只取证和安全收尾，不自动修代码。标准 clean 失败或超时，只停本任务容器并标“恢复未证实”。边界暂停保存剩余项，接续前校验断点 SHA 和审计。窗口结束撤销卡 2/5 隔离、保留原件。

## 截图与交接

截图按任务表 `screenshot_ready` 判断，不能由“代表项实测通过”推断。当前全部为 false，未启动截图服务。

正式交付仍须完成各组验证、新 L3、无设备安装、Native 核对和 ZIP 独立解压检查。黄区取得最终包后校验所有身份及 SHA，备份 CFE、检查新名冲突，再合入。CFE section 不授予资格。本草稿不触发黄区修改或 LATEST 切换。
