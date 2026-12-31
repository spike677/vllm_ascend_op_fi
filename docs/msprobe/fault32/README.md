# Fault32 · 输入数据类型强转低精丢失 · 视觉卷积 B/F 证据

**先看哪一层**　固定同一 rank，直接比较 `B/probe_phase/dumps/step0/` 和 `F/probe_phase/dumps/step0/`。真实卷积仅 `input_args[0]` 经过 E4M3FN 窄化再回到 BF16，每秩有 **364,688 / 393,216** 个输入值改变，权重和偏置均为 0 变化。模块输出有 **265,918 / 294,912** 个值改变。 服务查询确认两秩各命中一次，首读者为 `visual.position_add`。

`vision.input_quant`　·　`pfi_vision_input_quant`　·　[注入原理、实际调用链与恢复边界](INJECTION_LOGIC.md)

## 1. 实验与响应

| 项目 | 本次记录 |
|---|---|
| 模型与版本 | Qwen4 全权重 W4A8，DemonCATPFI W19 `0.5.0.dev2026123102` |
| 采集环境 | 2026-12-31，124 服务器，Ascend 910B4，物理卡 2、5，TP2。B、F 各用原生 `vllm serve` 实例，保留 `--enforce-eager`、前缀缓存及异步调度。 |
| 探针 | msProbe 27.0.0，`level="mix"`、`task="statistics"`、`summary_mode="statistics"`、`extra_info=true`。启动参数通过 `--additional-config` 指定 `dump_config_path`。 |
| 图文输入 | 两边的 `request.json` 字节相同。PNG 图片与提示词 `Describe the image in one sentence.` 一同提交给 `/v1/chat/completions`。`temperature=0`、`seed=42`、`max_tokens=1`。 |
| 基线 B | 未注入的原始首请求，完整图像 Prefill，对应进程 `step0`。 |
| 故障 F | 通过宿主 CFE 的 `pfi_vision_input_quant` 经 registry 启用 `vision.input_quant`。冷启动后先注入，再发送首个同图请求，真实命中的进程步号同样为 `step0`。 |
| 响应 | 两边 HTTP 200，均为 95 个提示 token、1 个生成 token，`finish_reason=length`。`message.reasoning` 都是 `The`，正文为空。 |

单 token 请求用于隔离首次 Prefill，响应相同也能观察到卷积和下游激活变化。本组证据不能判定完整图像描述的质量。

## 2. 包内路径与取证边界

本目录独立使用。`archives.json` 记录两个文件各自的 `bytes` 和 `sha256`。B 包共 10 个普通文件，F 包共 13 个，目录名及文件名区分大小写。

```text
B_dump.tar.gz
  B/probe_phase/dump_config.json
  B/probe_phase/dumps/step0/rank0/{dump.json,construct.json,stack.json}
  B/probe_phase/dumps/step0/rank1/{dump.json,construct.json,stack.json}
  B/evidence/{launch.json,request.json,response.json}

F_dump.tar.gz
  F/probe_phase/dump_config.json
  F/probe_phase/dumps/step0/rank0/{dump.json,construct.json,stack.json}
  F/probe_phase/dumps/step0/rank1/{dump.json,construct.json,stack.json}
  F/evidence/{launch.json,request.json,response.json}
  F/evidence/{enable.json,status.json,disable.json}
```

- 两包只选原始 `step0`，没有重编号。原始配置的 `step` 仍列出 B 的 `[0,1,2,3,4]` 与 F 的 `[0,1]`，表示整个采集进程允许记录的步号。这里的 B、F 都是各自进程的第一步。
- `dump.json` 存统计与参数，`construct.json` 存调用关系，`stack.json` 存调用栈。归档只调整路径，所有 JSON 逐字节保留，连同原采集环境的路径和字段。`launch.json` 含真实 argv 与环境。`response.json` 是请求观测记录，含 HTTP、用量和响应摘要。
- `enable.json`、`status.json`、`disable.json` 分别记录安装、命中与停注。查 `status.json → ranks[].value.report` 确认读者和操作数模式，查 `disable.json → ranks[]` 复核本秩恢复。没有单独的恢复请求归档。
- 本包不含 `.pt`。`data_name` 是原取证环境中的文件引用。下表逐元素计数来自当时保留的关键张量，本次已离线复算。仅靠压缩包可重查统计首差、传播和控制回执，不能从四个聚合统计量还原逐元素差值。

## 3. 同秩 step0 对 step0 的实测结果

按 `dump.json` 中 `data` 的原始插入顺序，分别完整扫描函数流与模块流。逐项核对事件名称和记录，不能按字母排序或先过滤到目标层。两秩各自得到相同的首差，表中序号从 1 开始。

| 事件流 | 全局首个差异 | 序位 / 总数 | 之前一致的节点 |
|---|---|---:|---|
| 函数 | `Functional.conv3d.0.forward` | 2 / 539 | `Functional.interpolate.0.forward` |
| 模块 | `Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0` | 3 / 812 | `Module.input_norm.FusedMMInputNorm.forward.0`、`Module.visual.input_norm.IdentityInputNorm.forward.0` |

**每秩数值变化**　两边张量转 FP32 后，以绝对差非零统计变化元素。rank0 与 rank1 各自与本秩基线比较，下列数值不跨秩相加。

| 位置与字段 | 变化元素 / 总元素 | 最大绝对差 |
|---|---:|---:|
| Functional `input_args[0]` 输入 | 364,688 / 393,216 | 0.03125 |
| Functional `input_args[1]` 权重 | 0 / 1,769,472 | 0 |
| Functional `input_args[2]` 偏置 | 0 / 1,152 | 0 |
| Functional `output[0]` | 265,918 / 294,912 | 0.102294921875 |
| Module `input_args[0]` | 0 / 393,216 | 0 |
| Module `parameters.weight` | 0 / 1,769,472 | 0 |
| Module `parameters.bias` | 0 / 1,152 | 0 |
| Module `output[0]` | 265,918 / 294,912 | 0.102294921875 |
| `visual.blocks.0.norm1` 输入 | 264,090 / 294,912 | 0.102783203125 |
| `visual.blocks.0.norm1` 输出 | 275,084 / 294,912 | 0.42578125 |
| `language_model.model.layers.0` 的 `hidden_states` | 520,816 / 778,240 | 0.54541015625 |
| `layers.0.linear_attn.in_proj_ba` 输入 | 130,211 / 194,560 | 5.13671875 |
| `layers.0.linear_attn.in_proj_qkvz` 输入 | 130,211 / 194,560 | 5.13671875 |

函数三个实参仍然都是 BF16。只有 `input_args[0]` 数值改变，均值从 `-0.01165771484375` 变为 `-0.01116943359375`。模块输出的 Mean 从 `0.01312255859375` 变为 `0.01300048828125`，Norm 均为 `219`。服务查询显示 `mode=patch_input_e4m3fn`、`gain=3`、`persistent_writes=0`。

`visual.position_add` 在投影后读取嵌入，`visual.blocks.0.norm1` 是后续可见读点。语言侧检查 `language_model.model.layers.0.Qwen4ExpDecoderLayer` 的 `input_kwargs.hidden_states`，再检查同一层两个线性注意力投影的输入。该模型实际使用 `attn_hyper_connection` 与 `GatedResidual`，没有 `layers.0.input_layernorm` 这个独立模块。配置里列出的候选名不保证运行时存在。

## 4. 首差落在 Attention 时如何排查

若对比工具把 `layers.0.self_attn.attn.Attention.forward.0` 标为首差，先确认本次是否观察到了真实视觉入口。单凭该记录无法把根因归到注意力内核。

1. **检查图片是否到达模型。** 对照 `request.json` 的 `image_url` 与实际 PNG 字节。没有图像载荷或只发占位文本时，编码塔可能没有执行，核对各秩 `hits`。
2. **检查缓存是否复用。** 同图已有 `runner.encoder_cache` 结果时，视觉投影可被跳过。核对两类缓存重置的控制回执，确认本次计数增加、两秩都出现目标卷积。必要时在冷启动后先注入，再发首图。
3. **检查是否取了 Decode。** 同一条长请求的 `step1` 可能只有语言解码。回到图像参与编码的首个 Prefill。本次两包都从各自的原始 `step0` 取数，无需时间偏移。
4. **检查比较顺序。** 对齐 rank、模型版本和调用序号，保留 `mix` 两条事件流。出现顺序不一致时先查路径分叉或漏采。重点比较 `input_args[0]` 的数值，不能用两端都是 BF16 来排除窄化损失。

### 四统计量碰巧相同时

另一次不同图片的实测中，目标模块输出的 `Max / Min / Mean / Norm` 在两端同为 `3.484375 / -3.1875 / 0.011474609375 / 276`，但每秩实际已有 227,081 个模块输出值改变。只看这些字段会把首差误报到下一层 LayerNorm。该示例用于说明舍入同值的风险，本目录两包只含表中主图。

有原始张量时，按 `data_name` 定位同秩同调用的输入、权重、偏置与输出。先核对形状和 dtype，再比较 `(B.float() - F.float()).abs()` 的非零个数与最大值。权重和偏置另比较连续字节。只有统计 JSON 且四个字段均相同时，应记录统计分辨率不足，不能直接宣称张量一致。

## 5. 一键核验

在本目录的 Bash 终端复制整个代码块。使用 Python 3 标准库，直接读取两个压缩包，无需解压、安装框架或连接设备。脚本校验摘要、字节数、成员集合、请求、全局首差、下游统计以及安装和清理回执。`changes` 依次表示函数输入、权重、偏置的记录是否改变。预期每秩输出 `[True, False, False]` 和 `hooks=0`，末行输出 `PASS vision.input_quant`。

```bash
python3 -I -B - <<'PY'
from pathlib import Path
import hashlib, json, tarfile

if not __debug__:
    raise RuntimeError("请勿关闭断言")
op, mode, gain = "vision.input_quant", "patch_input_e4m3fn", 3
F = "Functional.conv3d.0.forward"
M = "Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0"
manifest = json.loads(Path("archives.json").read_bytes())
assert set(manifest) == {"B_dump.tar.gz", "F_dump.tar.gz"}

def load(phase):
    path = Path(phase + "_dump.tar.gz")
    raw = path.read_bytes()
    assert manifest[path.name] == dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    ev = ["launch", "request", "response"]
    if phase == "F":
        ev += ["enable", "status", "disable"]
    names = {"probe_phase/dump_config.json"} | {"evidence/" + n + ".json" for n in ev}
    names |= {f"probe_phase/dumps/step0/rank{r}/{n}.json"
              for r in (0, 1) for n in ("dump", "construct", "stack")}
    with tarfile.open(path, "r:gz") as arc:
        assert len(arc.getnames()) == len(names)
        assert set(arc.getnames()) == {phase + "/" + k for k in names}
        assert all(x.isfile() for x in arc)
        docs = {k: json.load(arc.extractfile(phase + "/" + k)) for k in names}
    cfg = docs["probe_phase/dump_config.json"]
    assert cfg["level"] == "mix" and cfg["task"] == "statistics" and 0 in cfg["step"]
    assert docs["evidence/launch.json"]["argv"][:2] == ["vllm", "serve"]
    rsp = docs["evidence/response.json"]
    assert rsp["http"] == 200 and rsp["usage"]["completion_tokens"] == 1
    return docs

def first(b, f, prefix):
    keys = [k for k in b if k.startswith(prefix)]
    other = [k for k in f if k.startswith(prefix)]
    for i, (left, right) in enumerate(zip(keys, other), 1):
        assert left == right, ("调用顺序不同", i, left, right)
        if b[left] != f[right]:
            return i, left
    raise AssertionError(("没有发现统计差异", prefix))

B, T = load("B"), load("F")
assert B["evidence/request.json"] == T["evidence/request.json"]
on, query, off = [T[f"evidence/{k}.json"] for k in ("enable", "status", "disable")]
for doc, verb in zip((on, query, off), ("inject", "query", "clean")):
    assert doc["command"]["name"] == op and doc["command"]["verb"] == verb
    assert doc["exit_code"] == 0 and sorted(x["rank"] for x in doc["ranks"]) == [0, 1]
assert on["active_key"] == query["active_key"] and not off["active_key"]
for doc in (on, off):
    calls = doc["evidence"]["calls"]
    for name, result in [("reset_encoder_cache", [None]), ("reset_prefix_cache", [True])]:
        assert any(c["method"] == name and c["results"] == result for c in calls)
    assert all(x["encoder"]["caches"]["encoder_outputs"] == 0 for x in doc["ranks"])
assert off["recovery_proven"]
for x in off["ranks"]:
    assert x["bytes_verified"] and x["restored"] and x["idle_audit"]
    assert all(x[k] == 0 for k in ("hooks", "owners", "leases", "bindings"))
for item in query["ranks"]:
    rank, report = item["rank"], item["value"]["report"]
    a = report["attempts"]
    assert report["mode"] == mode and report["gain"] == gain and report["persistent_writes"] == 0
    assert a["hits"] == a["consumed"] == 1 and a["failed"] == report["rejected"] == 0
    assert report["readers"] == 1 and report["reader"] == "visual.position_add"
    key = f"probe_phase/dumps/step0/rank{rank}/dump.json"
    b, f = B[key]["data"], T[key]["data"]
    assert first(b, f, "Functional.") == (2, F)
    assert first(b, f, "Module.") == (3, M)
    assert b[M]["input_args"] == f[M]["input_args"] and b[M]["parameters"] == f[M]["parameters"]
    assert b[M]["output"][0] != f[M]["output"][0] and b[F]["output"][0] != f[F]["output"][0]
    assert b[F]["input_kwargs"] == f[F]["input_kwargs"]
    x, y = b[F]["input_args"], f[F]["input_args"]
    changes = [x[i] != y[i] for i in range(3)]
    assert changes == [True, False, False]
    assert all(x[i]["dtype"] == "torch.bfloat16" and y[i]["dtype"] == "torch.bfloat16" for i in range(3))
    assert b[M]["output"][0]["shape"] == f[M]["output"][0]["shape"] == [256, 1152, 1, 1, 1]
    assert f[M]["output"][0]["dtype"] == "torch.bfloat16"
    norm = "Module.visual.blocks.0.norm1.LayerNorm.forward.0"
    layer = "Module.language_model.model.layers.0."
    dec = layer + "Qwen4ExpDecoderLayer.forward.0"
    assert b[norm]["input_args"][0] != f[norm]["input_args"][0]
    assert b[norm]["output"][0] != f[norm]["output"][0]
    assert b[dec]["input_kwargs"]["hidden_states"] != f[dec]["input_kwargs"]["hidden_states"]
    for name in ("ba", "qkvz"):
        k = layer + "linear_attn.in_proj_" + name + ".AscendMergedColumnParallelLinear.forward.0"
        assert b[k]["input_args"][0] != f[k]["input_args"][0]
    print("rank", rank, "step0", F, changes, M, "hooks=0")
print("PASS", op)
PY
```

如需展开浏览，校验通过后分别执行 `tar -xzf B_dump.tar.gz` 和 `tar -xzf F_dump.tar.gz`。保留 B、F 两个独立根目录。

## 固定版本下载与 SHA-256

交付分支 `codex/yellow-unified-dev3102` · [提交 `3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469`](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469) · [单故障目录](https://github.com/spike677/vllm_ascend_op_fi/tree/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32)

把 [archives.json](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/archives.json) 与下列两个包保存在同一目录，在该目录执行 [README](README.md) 中的一键核验。

| 文件直链 | 字节数 | SHA-256 |
|---|---:|---|
| [B_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/B_dump.tar.gz) | 539,986 | `22d06ab414a45d67e0406aa213746c6ab81f9638ef97957a10781d30da4c9fa4` |
| [F_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault32/F_dump.tar.gz) | 559,312 | `03f44059cb9ad549d64e76f6f22bcdec434c970a07e95794dd6e17eda98640c3` |
