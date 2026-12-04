# B.1-r4 回显规范（待确认）

屏幕说明作用、结果和下一步；身份、SHA、完整统计留在 JSON。命令和退出码沿用现有契约。

## 开源参考与取舍

- [systemd 的 systemctl-show.c](https://github.com/systemd/systemd/blob/main/src/systemctl/systemctl-show.c)：状态先行，属性对齐，终端能力决定符号。采用结构，不复制其 C 实现。
- [kubectl HumanReadablePrinter](https://github.com/kubernetes/cli-runtime/blob/master/pkg/printers/tableprinter.go)：列表按固定列输出，类型决定列，机器数据与人读显示分开。采用 list 表格，不增加本产品的参数。
- [Terraform 1.5.7 UiHook](https://github.com/hashicorp/terraform/blob/v1.5.7/internal/command/views/hook_ui.go)：记录真实开始时间并周期提示，结束后独立汇总。参考 MPL-2.0 历史实现的设计，不复制源码、不引入依赖。
- [CLI Guidelines](https://clig.dev/#output)：结果 stdout、进度 stderr、解释失败并给下一步；无终端时避免装饰性输出。

统一采用轻量字段表，避免嵌套边框、动画和颜色承载唯一含义。中文按终端显示宽度对齐，不以字符串长度代替列宽。

## 回显内容

|命令|内容|
|---|---|
|show|人读名称 — 机制名（故障库行 · 覆盖性质）；环境/资格；作用、目标、模块、部署、范围；inject 命令|
|inject|是否开启、会话、金丝雀次数；query 命令|
|query|会话、请求来源、逐 rank 调用及合计、最近请求、快照；clean 命令|
|clean|字节恢复、金丝雀、资源审计、逐 rank 调用及合计；成功后“可继续服务”|
|效果报告|基线／故障／变化三列，列 NLL、PPL、非有限值；题数和回答变化|
|list|部署及能力列表；类别等扩展列放在后续实现|
|启动|API 和控制就绪、profile、响应 rank、日志|

show 始终显示环境和资格。正式登记由当前登记证明决定；证据缺失显示“未验证环境 · 未登记”。覆盖性质只使用原机理复现、机理模拟、现象代理三类，内部 coverage.type 保留。

失败的前三行依次是结论、中文原因、影响。影响分为“未改动状态，服务可继续”和“状态未知，暂停新流量”；前者需要无写入与服务健康两项证明，不能只凭 exit 4。随后显示完整错误码、处理办法和只读 query 命令。对照表见 [错误说明](cli-output-preview-20261204/error-codes.md)。

## 版式

- 对齐中文字段，使用全角标点，中英文和数字之间留空格。整数加千分位，单位为秒、MiB。
- 具名操作不超过 12 行，正文不超过 100 列；过长标题在覆盖字段处分行。list 单独成表。
- 末行保留完整 `JSON_FILE=/绝对路径`，路径不折断。原件 SHA 放进 JSON。
- 结果写 stdout，真实阶段及等待时长写 stderr。没有开启时间原件时省略持续时长。

## 数据口径

目标来自去重后的 resolved_targets；实际命中来自本次 rank 计数。请求来源分别统计业务、测量和金丝雀。调用数与元素数分别记录；元素级统计当前显示“本版未提供”。缺 rank 或计数冲突显示状态未知。

快照按每 rank 的 bytes/limit 计算 MiB 和百分比，达到警告阈值提示先 clean。持久 Worker 到宿主的临时快照仍随请求增长。

NLL 使用同前缀 teacher-forcing 参考位置，PPL 为 NLL 的指数；变化列分别显示差值、比值。基线与故障数值从原件计算，并与已有摘要核对。“原 4 题测量回答”只描述测量题，截图题单独记录。缺值为“—”；NLL 下降表示该组参考位置的损失降低。

恢复成功需要字节、金丝雀、全 rank 资源三项证明。缺少任一项时显示恢复未证实并暂停新流量。

## 当前评审与实施

[样张](cli-output-preview-20261204/README.md)、[49 项归类](cli-output-preview-20261204/descriptions.md)、[映射勘误](cli-output-preview-20261204/coverage-review.md)。第 7 行以 MLP 行置零为主变体，投影增益保留为第二变体；第 28 行分母重复贡献未实现，query32 归第 35 行。

本轮先确认归类与样张，再接入 r4，完成 CPU、原件回放和 A2 第 7／14／30 行验证。当前发布包及黄区 LATEST 保持原版本。
