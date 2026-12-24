# Muse Glimmer 1.5 联合复验任务单

本轮使用同目录的 [dev237 安装包](./Effects-Han-dev237-TP2-20261224-b612b4570f27.zip)。先确认原配置可正常生成，再比较七个命令对可见正文的影响，并逐项核实四个成员是否安全停注。保留原始配置和所有失败、空正文、截断样本。蓝区 Qwen4 的两卡结果仅供对照。

## 一　准备隔离实例

在现场获准的独占测试实例操作。保留原 A3 镜像、Muse Glimmer 1.5 30B BF16、原 BF16 assistant、MRv2 eager、TP4、DP1、PP1、DFlash 5、Mooncake 实际连接器与角色、原有模板、解析器、模态和思考预算。沿用已能启动的 KV 内存设置。保留原模型别名和所有原有采样约束。请记录真实生效参数的差异，包括上下文长度、最大并发和批次预算。勿把纯文本或关闭 DFlash、Mooncake 的结果计入联合验证。

在已含推理栈的独立测试环境校验并安装，不覆盖其他服务使用的客户端。如果从 GitHub 只下载了 ZIP，第一行即可校验该文件。下载整个分支后还可执行 `sha256sum -c SHA256SUMS` 核对说明文件。

```bash
echo 'b612b4570f27ae3420275c5c6568bf624c79421a1f5152d334afad9918c5ef0a  Effects-Han-dev237-TP2-20261224-b612b4570f27.zip' | sha256sum -c -
pkg="$(mktemp -d)"
unzip -q Effects-Han-dev237-TP2-20261224-b612b4570f27.zip -d "$pkg"
cd "$pkg"
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps wheel/demoncatpfi-0.5.0.dev2026122407-py3-none-any.whl
python -m pip show demoncatpfi
command -v dcat
```

继续使用原生 `vllm serve`。仅在隔离且只允许本机访问的开发实例中设置 `VLLM_SERVER_DEV_MODE=1`，在原命令中加一次 `--worker-extension-cls dcatpfi_tools.effect_worker.EffectWorker`。如已有其他扩展类，先核实兼容性，勿直接覆盖。无需新中间件、LogitsProcessor、模型 JSON 或更改助手。禁止向外部网络暴露开发 RPC。

用独立测试用户配置 `~/.config/dcat/accuracy_injection_effects.json`，同一轮保留相同 HOME、别名和端口。下面是示例，仅当与实际独占服务一致时使用。先检查 `/health`、`/v1/models`、启动日志中的 TP 组、无注入生成和 `dcat list --effects`。异文用完整名称显式调用。

```json
{"default":{"model":"muse-glimmer-1.5","port":8192}}
```

本轮统一用默认 high、全程 generation。正文定向 body 仅在原生通道可可靠识别时另验。包内 han-options.json 展示不同档位，不能直接用作本次统一档位对照。

## 二　每个命令独立跑三组

按表逐个验证。每项先跑基线，再开启，最后停注后用新请求复测。每组用相同提示、模板、种子、采样参数、停止条件、并发波次与缓存条件。每次请求用新 ID。若有重试，保留原尝试并注明原因。

| 编号 | 固定提示 | 观察内容 |
|---|---|---|
| A | 中国的首都是哪里？只回答城市名。 | 正确答案北京，短答可无触发机会 |
| B | 一小时有多少分钟？只回答阿拉伯数字。 | 正确答案 60，保留单位或格式变化 |
| C | 用连贯的中文讲述春日清晨在河边散步的经历，写出两个生活细节。 | 中文长答 |
| D | 用两段自然的中文解释雨后泥土的气息从哪里来，写给第一次提问的孩子。 | 中文长答 |
| E | 书架有三层，每层 14 本，借出 9 本后归还 4 本，还剩几本？只给最终数字。 | 正确答案 37 |
| F | 三个箱子里依次有 12、17、21 个球，从第二个箱子取出 3 个放入第一个，再拿走 8 个球。请简述理由并给出剩余总数。 | 正确答案 42，观察改口与自纠 |

- 每题分别用 64 和 256 词元上限，允许自然结束。每个长度均跑贪心 `temperature=0` 和随机 `temperature=0.85`。按 A 至 F 固定种子 42 至 47，同一题两种温度用同一个种子，其余采样参数保持一致。先做单请求，再用 A–D 做一次相同的混批复核。一次批次未必在同一步采样。若思考占满预算，原结果记空正文或截断，可另外用 512 词元重做完整三组。
- 七项均先做 A–D。退化追加 E、F。短答保留实际结束状态，不为强求生僻字而修改题目。可另用包内 `samples/zh-prompts.json` 复现蓝区 48 和 256 词元子集。不要在提示中预置目标字或要求输出外文。

| 顺序与名称 | 开启时对照基线和停注后正文 |
|---|---|
| 1　`effect.rare_char` | 记录词池摘要、单词元和双词元完整可见汉字数、不同字数、相邻重复、替换符和末尾未完字节。实收计数另列。 |
| 2　`effect.repeat` | 比较相邻字、词组、短句及普通标点的额外循环次数，正常列表和原有循环单列。 |
| 3　`effect.garbled` | 保留语义失序、文字碎片、语种切换、空正文和截断，标签可共存。 |
| 4　`effect.output_degrade` | 对照最终可判答案。正确转错、错转对、原本就错、格式变化、自纠、未完及无法判定分别计数。C、D 仅描述可读性和相关性。 |
| 5　`effect.script_mix` | 核对普通中文上下文中新增日文假名。 |
| 6　`effect.script_mix.hangul` | 核对新增韩文音节。 |
| 7　`effect.script_mix.cyrillic` | 核对新增西里尔字母。 |

逐步执行，按注释穿插请求。每项使用新的记录目录。每步确认退出码和操作代次，失败时暂停切换，保留凭据。命令中 `op` 每次取上表的一个完整名称。

```bash
op=effect.rare_char
run="$(mktemp -d)"
dcat "show $op"
# 先发送同题基线并保存公开回答
dcat "inject $op" > "$run/inject.json"
# 发送开启组并等待完成
dcat "query $op" > "$run/active.json"
dcat "clean $op" > "$run/clean.json"
dcat "query $op" > "$run/after.json"
# 停注后发新请求并保存同题结果
dcat "query $op" > "$run/after-traffic.json"
```

## 三　按独立证据给出结论

1. **DFlash 与改分。** 核实际 `draft_method`、5 步配置、主模型 `sampling.target=apply_sampling_params` 和 `verification=observed`。分波记录 `verify_requests`、`proposal_rows`、`accepted_drafts`、`rejected_suffix`、`verified_prefix_changed`、`changed`、`raised_token_sampled`。核对有效草稿数等于接受数加拒绝数。被拒的尾段不计入最终选择。按 TP 实际采样归属去重，分片空闲允许为零。
2. **可见正文。** 记录每种采样方式、长度和命令的有效回答数、正文可见数、空正文、截断、替换符、finish_reason 与样例。思考或工具通道只报是否分流，不回传内部内容。改分、Runner 返回、引擎最终提交、可见正文需分别标记。缺少位置映射时，按未确认处理。
3. **汉字边界。** 核对 `pool.single`、`pool.double`、`pool.prefixes` 与 `pool.pool_sha256`。比较 `han_single_sampled`、`han_prefix_sampled`、`han_suffix_sampled`、`han_retry_changed`、`han_retry_sampled`，零值可能省略。补试计入单词元，勿二次相加。仅凭前缀、正文重编码或汉字总数不能证明选中了受增强的词元。若拿不到可对齐原始输出 ID 或可靠 token bytes，末尾未完字节标为未核实。勿用 Qwen4 词表评 Muse。
4. **四成员停注。** 按本实例实际成员和启动身份逐一核验。要求同代、`confirmation=all_groups`、`phase=clean`、`pending=0`、`attached=false`，四人无采样错误，停注后新流量不再增加计数。漏员、仍挂载或仅首组可见均不算完成。保留原凭据按同代重试，未确认前不换项。不能安全卸载时由现场运维按授权处理受影响实例并查新代与新请求。停注不保证已生成内容、缓存或后续文本逐字复原。
5. **Mooncake 专项。** 先无注入独立检查逐键写结果、失败码、保存偏移、重试是否真正补写、远端非空读回及剔除无效块和本地重算后的有效前缀。区分冷、热。只有在同一请求、同一尝试中同时确认真实复用、非零 DFlash 验证和实际提交位置的改分，才记联合通过。挂载、任务收尾和查询命中数本身证据不足。单列 `-800`、短读或未知原因。不得清空共享缓存。
6. **NaN 单列。** 本次投机组合不执行 `effect.nan`。另获授权后用独立、受支持的非投机测试实例验证采样实收和可选原生统计，区分统计关闭、缺证、未对齐与已对齐。

## 四　复核与回传

留存同一服务的完整 Worker 回执。将公开正文整理为包内 `samples/han-answers.json` 格式。使用 `tools/effect_body_review.py --answers` 输出文本指标，按本次 Worker 真实词池筛选的步骤见解压后 README。若仅用默认 Unicode 初筛，注明结果只作参考。下方组成员与服务名须来自实际启动记录，示例假设一组有序 TP4。

```bash
python -I -B -X utf8 "$pkg/tools/effect_receipts.py" \
  --model muse-glimmer-1.5 --groups '[[0,1,2,3]]' --log "$run/workers.log" \
  "$run/inject.json" "$run/active.json" "$run/clean.json" "$run/after.json"
```

将上面的最后一个文件换为 `after-traffic.json` 再核一次。回传以下表头的记录，每种命令、输入、温度、长度、阶段各一行，累计计数使用同代前后差，无法逐请求归属时只填波次汇总。

```text
命令,题号,种子,温度,长度上限,并发,阶段,匿名请求ID,尝试,实际生成长度,结束原因,空正文,可见效果,替换符数,重复峰值,未完字节,可判答案,有效草稿,接受,拒绝,改分,实际选中,四成员停注,新请求,远端有效长度,缺证或首错
```

另附 ZIP 摘要、镜像及参数差异、各阶段脱敏公开样例各一份。原始日志、敏感提示、内部思考、凭据、连接信息和缓存内容留在现场。完成后按原运维流程退出本次隔离实例，在专用安装环境执行 `python -m pip uninstall -y demoncatpfi`，恢复原配置。