# B.1-r4 回显规范（待样张确认）

本稿只定义显示。r3 产品、Worker、机制、Native、登记、数值、退出码和 JSON_FILE 契约均不改。当前只生成离线样张；负责人确认后才把渲染器接入产品并进行 CPU、16 份回放、A2 库行 7/14/30 验证（原错标 18 的 under4）。黄区继续 r2。

## 开源参考与取舍

- [systemd 的 systemctl-show.c](https://github.com/systemd/systemd/blob/main/src/systemctl/systemctl-show.c)：状态先行，属性对齐，终端能力决定符号。采用结构，不复制其 C 实现。
- [kubectl HumanReadablePrinter](https://github.com/kubernetes/cli-runtime/blob/master/pkg/printers/tableprinter.go)：列表按固定列输出，类型决定列，机器数据与人读显示分开。采用 list 表格，不增加本产品的参数。
- [Terraform 1.5.7 UiHook](https://github.com/hashicorp/terraform/blob/v1.5.7/internal/command/views/hook_ui.go)：记录真实开始时间并周期提示，结束后独立汇总。参考 MPL-2.0 历史实现的设计，不复制源码、不引入依赖。
- [CLI Guidelines](https://clig.dev/#output)：结果 stdout、进度 stderr、解释失败并给下一步；无终端时避免装饰性输出。

统一采用轻量字段表，避免嵌套边框、动画和颜色承载唯一含义。中文按终端显示宽度对齐，不以字符串长度代替列宽。

## 固定格式

首行：状态标记、结论、完整机制名、耗时。耗时来自本次操作计时，离线样张使用对应 run.json；没有计时就省略。

具名命令总长目标 ≤12 行、可见正文 ≤100 列。其次是对齐的中文字段；最后给下一步命令和原件位置。状态统一为“已开启 / 已关闭 / 可用 / 不可用 / 被拒绝 / 状态未知 / 恢复未证实”。TTY 且 UTF-8 时可以用 ●，其他情况使用 [OK]、[FAIL]、[UNKNOWN]；不依赖颜色。

最后一行严格保留 `JSON_FILE=/绝对路径`，不给它加“详情:”前缀，不拆行、不截断。**需要确认的版式例外**：绝对路径超过100列时，该机器接口行允许超宽；不能为了截图破坏 r3 套件解析。样张统计正文和机器接口宽度分别报告。SHA 与证据原件完整留在 JSON，长说明可摘要并指向说明表。命令、错误码和数字不能静默截断。

正文通常4–10行；list和全会话query可超12行。多rank不隐藏：若未来rank数导致超12行，完整展示rank，不能为了行数隐去故障。当前TP2样张满足12行。

## 各命令内容

|命令|固定内容|
|---|---|
|list|部署、实际profile、可用/受限数；每机制一行，列状态、名字、库行。状态取本部署，不取静态目录|
|show|作用与覆盖类型、登记目标、最多5类模块和其他、非layers目标、本部署、三层范围、效果及限制、inject提示|
|inject|已开启并等待合格请求、owner/代际；原件有金丝雀次数或阶段耗时才显示；下一步 query|
|query|owner/代际、业务/测量/金丝雀分别计数、rank0/rank1调用统计和合计、最近请求、持久快照、元素统计边界、clean提示|
|clean|字节/金丝雀/两rank资源证明、各rank本周期调用及合计、恢复成功后提示“可继续服务”；恢复未证实则暂停新流量；不得用最近query代替clean累计值|
|effect report|ΔNLL、PPL比值、非有限logits数、题数、原 4 题测量回答变化在前，证据路径/SHA在后|
|启动|API与控制就绪分别说明、profile、实际响应rank、可用机制数、日志；不能由进程存在推断就绪|

失败在前3行交代结论、原因（完整错误码）、影响；随后是处理。影响未知时写“状态改动和服务可用性待核对”，不能从exit 4自动推断无写入。恢复未证实必须提示暂停新流量；只读query可用于核对，不把重复clean写成必然安全的通用恢复办法。

## 统计与范围

1. show 只数 `resolved_targets` 的去重目标，并记录原始列表数量；层号由 `.layers.N.` 提取，展示实际层号集合/步长。最多5个模块类别，其余合并；最终norm等不在layers下的目标单列。登记目标不等于实际命中。
2. `coverage.type=reuse` 只译作“复用能力”，**不能译成原机理复现**。公共编号与故障库行号分列；18.variance_under4 对应库行30。说明表将原始semantic_role、transform、fidelity、coverage与改写文字并列，供逐条评审，不使用静态implementation_status授予资格。
3. query从`ranks[].counters`取施加/改变/失败，合计从完整rank记录交叉核验`known_rank_total`。缺rank、缺数值或合计不一致，首屏写状态未知；缺项不填0。调用数不是元素数；跨rank相加不是独立请求数。
4. 请求分别来自宿主`presentation.request_counts`。业务1+测量8是9，金丝雀2另列；不得把三类求和后称“9个总请求”。最近请求只读取`recent_requests[-1]`：普通路径可有ID和coverage，KV 只有序号时只显示“#9”等实际序号。不跨原件拼接请求。
5. 持久快照取本次query的`persistent_snapshot`，按每rank bytes/limit_bytes计算MiB和百分比；warning/exceeded原样决定提示，保留70%阈值语义。两rank快照相加不与单rank上限比较。row14 query约1.79MiB/16MiB，clean约3.57MiB，禁止混用。
6. 元素级统计写“本版未提供”。report的非有限logits数也不能冒充注入变化元素数。v1.1若补元素数/最大差，需要评审Worker读回，参考`fault_injection/effect_summary.py`；r4不做。
7. 已验证范围严格读`validated_range`；服务容量读当前部署`range`，上下文与生成容量不能当作已验收参数。当前请求没有长度原件时不显示对应字段；显示层不放宽或新增门禁。跨profile按实际字段展示，不能统一硬填1024/4。

## 进度、兼容性与性能

进度只写stderr，已知真实事件用中文（查询能力、检查准入、建立金丝雀基线、排空、关闭与恢复校验）。没有独立阶段事件时只显示“开启中，已等待N秒”，不伪造阶段或n/6进度。不显示内部RPC方法名。完成摘要属于stdout。

保留JSON_FILE单次落盘、原始JSON结构和退出码；不为显示重发RPC，不新增dcat参数，不将样张说明写入CFE或改登记内容。正式阶段由一个纯渲染层输入JSON及显式显示上下文，供五命令/report/启动共同使用。

r3报告2.2的性能边界继续成立：list逐机制查询、inject金丝雀、clean恢复验证耗时不由排版解决。缓存/单socket留到v1.1；resource_tracker退出警告不能因新排版隐藏。持久Worker→宿主快照仍增长，宿主有界回包不等于端到端固定内存。

## 样张与实施门禁

见 [样张总览](cli-output-preview-20261204/README.md)、[49项说明表](cli-output-preview-20261204/descriptions.md)。成功样张来自 r3 最终 7/14/30 原件（原始目录 row-18 保留）；失败/未知样张逐一标注真实原件或离线故障夹具，不能当作NPU新证据。所有输入、选择字段、派生统计和输出记SHA。

批准样张后：接入统一渲染层 → CPU与黄金文件（16份r2原件及r3三项）→ 三项A2同窗口 → 与r3数值/恢复比对 → r4新标签。期间黄区r2不切换，r3包和截图冻结文件不改。

## 本轮样张修订（2026-12-04）

- 缺失数据不占位；不出现“耗时未提供”等文本。状态未知、恢复未证实等安全结论仍明确显示。元素级统计保留“本版未提供”。
- 中文字段使用全角冒号、分号、括号；中英文和数字间留空格。数值使用千分位，单位为秒、MiB。机制名、命令、路径、SHA 不改写。
- 部署显示为可读名称，如“Ascend 910B4 · vLLM-Ascend 0.26 · CANN 9.1.0 · Qwen3.8-27B W8A8 · TP2”。原始版本和身份仍在 JSON；模型显示名来自负责人确认的本组合名称，不由匿名部署 SHA 猜测。
- 效果报告标题为“效果报告”；“原 4 题测量回答”只指测量的四道短题，不代表截图排序题。report 在 clean 后执行，不再提示 query。
- 浮点摘要用 6 位有效数字，完整精度留在原件。ΔNLL 为负时才提示“变化不等于退化”。截断、资格、元素数定义等说明放在此处，不重复占据回显。
- 第 7 行截图排序题三轮相同；测量原 4 题的回答可有变化，两者必须分开陈述。第 18 行是 api_half；方差两档是第 30 行。见行号勘误。
- 每个样张最后一行保留 JSON_FILE。report 使用原命令 --output 的真实保存路径；历史屏幕 JSON 没有路径时，将其解析副本保存为本地 JSON，并在索引中记录来源，不能伪造服务器路径。
