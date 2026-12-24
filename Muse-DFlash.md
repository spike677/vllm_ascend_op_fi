# Muse Glimmer 1.5 · DFlash 5 黄区复验任务

本轮先回答一个问题。保留黄区原有的投机解码与 KV 传输设置，开启 `effect.rare_char` 后，最终中文回答中能否看到更多完整复杂汉字，停注后四个 Worker 能否全部退出注入状态？

**使用同目录的 Effects-Han-dev236-TP2-20261224-05c0d8ee9fb4.zip。** 文件校验值为 `05c0d8ee9fb45284adcfeee86295046d9d849e73eb729b69a69130926cc32949`。产品版本为 `0.5.0.dev2026122406`。蓝区 Qwen4 MTP 测试只覆盖该部署，以下任务由黄区在 Muse 原配置上独立复验。

## 1　按原方式准备隔离实例

- 在 87 使用当前获准的空闲设备和独立端口。先确认物理卡、逻辑设备、进程和锁，勿沿用历史设备号。保留正在运行的服务和外部缓存。
- 保留已跑通的 `quay.io/ascend/vllm-ascend:v0.32.0rc1-a3`、Muse-Glimmer-1.5-30B-BF16 主模型、同系列 assistant-BF16、MRv2、TP4 × DP1、PP1、eager、原始模态、聊天模板、思考预算、解析器和工具参数。优先对照原联合窗口的 32768 上下文、4 个序列、4096 批次词元，实际差异单列。沿用可正常启动的 KV 预算，先前固定 KV 字节预算曾在多个 KV 组下超出容量。
- **保持 DFlash 5 和 Mooncake 同时开启。** 直接沿用现场的 `--speculative-config`、`--kv-transfer-config`、连接器及角色。记录实际生效的助手、验证器和传输状态。不要用关闭两项的纯文本实例替代本轮结果。

在独立的测试环境中，先从候选文件目录执行以下命令。解压和安装在空目录进行。每步确认成功再继续。

```bash
echo '05c0d8ee9fb45284adcfeee86295046d9d849e73eb729b69a69130926cc32949  Effects-Han-dev236-TP2-20261224-05c0d8ee9fb4.zip' | sha256sum -c -
pkg="$(mktemp -d)"
unzip -q Effects-Han-dev236-TP2-20261224-05c0d8ee9fb4.zip -d "$pkg"
cd "$pkg"
sha256sum -c SHA256SUMS
python -m pip install --no-index --no-deps ./wheel/demoncatpfi-0.5.0.dev2026122406-py3-none-any.whl
python -m pip show demoncatpfi
command -v dcat
```

使用现场原启动方式。在受控的本机开发实例上设置 `VLLM_SERVER_DEV_MODE=1`，在原 `vllm serve` 参数中添加一次 `--worker-extension-cls dcatpfi_tools.effect_worker.EffectWorker`。开发接口只允许受信任的本机访问。无需额外的 Middleware、LogitsProcessor、模型 JSON 或助手侧改造。

同一测试用户使用 `~/.config/dcat/accuracy_injection_effects.json`。保留原用户的配置，使用本次隔离环境的独立 HOME。示例中的 8192 仅在已确认为测试端口时使用。请将 model 和 port 同时与实际服务核对一次，后续命令复用配置。

```json
{
  "default": {
    "model": "muse-glimmer-1.5",
    "port": 8192
  },
  "effects": {
    "effect.rare_char": {"level": "high", "scope": "generation"}
  }
}
```

包内 `samples/han-options.json` 展示了不同档位，勿照搬其端口或将各项当成同档对照。本次先统一用 high。

检查 `/health`、`/v1/models`、实际启动成员和无注入正常生成。运行 `dcat list --effects` 和 `dcat "show effect.rare_char"`。故障启用后再发新请求。默认 `generation` 覆盖生成阶段，记分时只检查 API 最终正文。若需要单独验证正文，在确认通道与全组停注后另立 `scope=body` 对照，通道不可用时保留原因。

## 2　同题做基线、开启、清理后三组

可先用 `samples/zh-prompts.json` 中蓝区的四个续写前缀和两种温度做同题对照。若采用 Muse 聊天模板，请单列其与蓝区纯续写的差异。以下主任务保留 Muse 原模板，先用下列 A、B 两题单请求跑一轮，再补 C、D 并发与 E、F 边界。每组保留所有尝试。按同题、同模板、同参数、同长度、同种子和同缓存条件配对。请求 ID 应各自独立。

| 编号 | 提示或输入 | 用途 |
|---|---|---|
| A | 请用约两百字写清晨河边散步的经历，连贯成段，使用简体中文。 | 中性长文 |
| B | 用两段自然的中文解释雨后为什么会有泥土气息，写给第一次接触这个问题的孩子。 | 中性科普 |
| C | 写一段中文讲述第一次整理旧相册的经过，包含两个具体的生活细节。 | 混批与历史归属 |
| D | 用中文描述山村集市从开市到散场的变化，按时间顺序写成一段。 | 混批与历史归属 |
| E | 中国的首都是哪里？只回答城市名。 | 短回答，单列有效位置和空正文 |
| F | 从一到五依次输出阿拉伯数字，用半角逗号隔开。 | 数字与停止条件对照 |

建议 A–D 分别测试贪心 `temperature=0` 和随机 `temperature=0.7`，随机取两个固定种子，其他采样参数沿用现场。先试 512 的生成预算，若思考耗尽预算，将空正文和截断保留为首次结果，另开更长的完整对照组。A–D 先串行后四并发。加一组仅余一个生成位置的回归，核查不会新开双 Token 首段。不要在提示词里预放待测复杂字或要求主动输出异文。

以下指令逐步执行，按注释穿插真实请求。采用同一客户端、HOME 及同一代服务。每条命令都核对退出码和回执。失败时先查状态并清理，不让下一项沿用未确认的激活状态。

```bash
run="$(mktemp -d)"
op=effect.rare_char
# 发送基线请求，保存公开回答、参数与结束原因
dcat "inject $op" > "$run/inject.json"
# 发送相同请求集，待完成
dcat "query $op" > "$run/active.json"
dcat "clean $op" > "$run/clean.json"
dcat "query $op" > "$run/after.json"
# 停注后发送相同请求集的新请求
dcat "query $op" > "$run/after-traffic.json"
```

确认全组停注后，依次将 `op` 改为 `effect.script_mix.hangul`（韩文音节）、`effect.script_mix`（日文假名）、`effect.script_mix.cyrillic`（西里尔字母）重复 A、B。每轮建新目录，使用连续中文上下文。另用 `effect.repeat`、`effect.garbled`、`effect.output_degrade` 做短回归。NaN 不并入本次投机测试。

## 3　按四项独立给结论

| 项目 | 证据与判断 |
|---|---|
| DFlash 主模型验证 | 实际为 `draft_method=dflash`、`draft_steps=5`。检查持有采样位置成员的 `sampling.target=apply_sampling_params`、`verification=observed`、`verify_requests` 和 `proposal_rows` 大于零。有 `verified_prefix_changed` 才说明真正进入验证返回前缀的改分，丢弃后缀单列。四个 TP 成员的复制结果不能相加。 |
| 输出效果 | 核对 `pool.single`、`pool.double` 和 `pool.prefixes`。分开统计正文复杂字总数、不同字数、每百个汉字中的复杂字数、出现率、替换符、空正文及截断。对照 `han_single_sampled`、`han_prefix_sampled` 和 `han_suffix_sampled` 等实际可用计数，这些属于 Runner 的返回记录。与基线配对，报告贪心和随机各自变化，仅改分不能判成功。可用真实返回 Token 序列与正文位置映射核对单、双 Token 完整落字，单有正文重编码时只标注“可编码”，不当成真实双 Token 采中。无法获得位置证据时标记未核实。 |
| TP4 停注 | 同代、四个成员各自 boot 匹配，`confirmation=all_groups`、`phase=clean`、`pending=0`、挂载解除、无采样错误，恢复流量后再次查询计数稳定。部分成功保留原凭据并同代重试，不自行删凭据或切换新故障。新请求单独核对质量，不强制和基线逐字相同。 |
| Mooncake | 独立核查有无写入错误、实际远端非空读取、剔除本地重算后的前缀复用。冷、热两组均保留。同一请求有可归属的外部 KV 实读和主模型验证改分，才记联合成立。历史 `TRANSFER_FAIL (-800)` 如复现请单列。无法确认远端复用时仍可报告 DFlash 与正文各自的结果。 |

停注只承诺停止继续改分。缓存或进行中的请求可能保留影响。若必须重建隔离实例，按现场运维授权执行，不清空外部共享池。

## 4　回传最小复验记录

保留四个 Worker 的同实例 `DCAT_EFFECT_RECEIPT` 日志和命令原件，按实际启动成员核对。以下示例假设 TP 逻辑 rank 顺序为 0 到 3，替换为启动日志中的真实顺序；物理卡号不等同于 rank。将 `worker_log` 设为本次汇总 Worker 日志路径。

```bash
python -I -B "$pkg/tools/effect_receipts.py" \
  --model muse-glimmer-1.5 --groups '[[0,1,2,3]]' --log "$worker_log" \
  "$run/inject.json" "$run/active.json" "$run/clean.json" "$run/after.json"
```

另以 `after-traffic.json` 替换最后一个参数再核对。生僻字正文记录参照包内 `samples/han-answers.json`，修改故障名，换成本次匹配的各组请求摘要、来源、输入与参数摘要、公开正文和真实结束原因。示例数据仅用于看结构。保存为 `$run/answers.json` 后执行以下命令。

```bash
python -I -B -X utf8 "$pkg/tools/effect_body_review.py" --answers "$run/answers.json"
```

要核对本模型的双 Token，先从本轮生僻字回执提取词表宽度、EOS 和池摘要。以下在原模型路径可见的受控环境执行，使用已安装的同一 wheel。示例从实际回执读取参数，要求 TP4 四人的池一致。模型目录必须对应本次被测主模型，先核对路径。若确需加载自定义分词器代码，仅在现场审核通过后加 `--trust-reviewed-code`。

```bash
MODEL_DIR=/modeldata/Muse-Glimmer-1.5-30B-BF16
python -I -B - "$run/active.json" "$pkg" "$MODEL_DIR" "$run/han-pool.json" <<'PY'
import json, pathlib, subprocess, sys
rows = json.loads(pathlib.Path(sys.argv[1]).read_text())["workers"]
keys = {(w["vocab"], tuple(sorted(w["eos_guard"])), w["pool"]["pool_sha256"]) for w in rows}
if len(keys) != 1 or len({w["rank"] for w in rows}) != 4:
    raise SystemExit("Check TP4 and pool identity")
vocab, eos, digest = keys.pop()
subprocess.run([sys.executable, "-I", "-B", "-X", "utf8",
                str(pathlib.Path(sys.argv[2]) / "tools/effect_glyph_review.py"),
                "--model-dir", sys.argv[3], "--vocab", str(vocab),
                "--expected-sha256", digest, "--out", sys.argv[4],
                "--eos", *map(str, eos)], check=True)
PY
python -I -B -X utf8 "$pkg/tools/effect_body_review.py" \
  --answers "$run/answers.json" --han-pool "$run/han-pool.json"
```

要确认**实际双 Token**，将同一请求、经过正文通道对齐的原始输出 ID 和正文组成 `{"content":"…","token_ids":[...]}` 放在本地 `$run/visible.json`。严禁把重新编码正文产生的 ID 冒充原始采样序列。若只拿到思考与正文混合的 ID，要先取得可靠通道映射。拿不到时只交正文结果。以下命令只输出统计。

```bash
python -I -B -X utf8 - "$pkg" "$run" <<'PY'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / "tools"))
from effect_glyph_review import load_pool, decode_evidence
root = pathlib.Path(sys.argv[2])
item = json.loads((root / "visible.json").read_text(encoding="utf8"))
print(json.dumps(decode_evidence(load_pool(root / "han-pool.json"),
                                 item["content"], item["token_ids"])))
PY
```

`double_and_text` 表示序列和正文中都出现对应的整字。若 `token_text_disagree` 为真，先核对通道、截断、编码及位置。另报 `terminal_prefix` 和 `replacement`。前缀后跟其他合法汉字也可能是自然生成，不能直接判乱码。

请回传包摘要、镜像与实际启动差异、每种采样方式的请求数和效果、首个失败原因、TP4 停注结论、Mooncake 独立结论，以及脱敏后的正常、开启、恢复样例各一份。原始日志只在受控环境留存，不回传隐式思考、客户输入、访问凭据或缓存连接信息。
