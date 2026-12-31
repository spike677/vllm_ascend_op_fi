# Fault16 · 低精度误差累积 · 视觉卷积 B/F 证据

**先看哪一层**　固定同一 rank，直接比较 `B/probe_phase/dumps/step0/` 和 `F/probe_phase/dumps/step0/`。真实卷积的输入、权重、偏置三个私有操作数都经 FP16 截尾。模块原输入和持久参数保持不变，输出每秩有 **294,237 / 294,912** 个值改变。 服务查询确认两秩各命中一次，首读者为 `visual.position_add`。

`vision.compute_precision`　·　`pfi_vision_compute_precision`　·　[注入原理、实际调用链与恢复边界](INJECTION_LOGIC.md)

## 1. 实验与响应

| 项目 | 本次记录 |
|---|---|
| 模型与版本 | Qwen4 全权重 W4A8，DemonCATPFI W19 `0.5.0.dev2026123102` |
| 采集环境 | 2026-12-31，124 服务器，Ascend 910B4，物理卡 2、5，TP2。B、F 各用原生 `vllm serve` 实例，保留 `--enforce-eager`、前缀缓存及异步调度。 |
| 探针 | msProbe 27.0.0，`level="mix"`、`task="statistics"`、`summary_mode="statistics"`、`extra_info=true`。启动参数通过 `--additional-config` 指定 `dump_config_path`。 |
| 图文输入 | 两边的 `request.json` 字节相同。PNG 图片与提示词 `Describe the image in one sentence.` 一同提交给 `/v1/chat/completions`。`temperature=0`、`seed=42`、`max_tokens=1`。 |
| 基线 B | 未注入的原始首请求，完整图像 Prefill，对应进程 `step0`。 |
| 故障 F | 通过容器 `dcat` 启用 `vision.compute_precision`。冷启动后先注入，再发送首个同图请求，真实命中的进程步号同样为 `step0`。 |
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
| Functional `input_args[0]` 输入 | 386,342 / 393,216 | 0.4921875 |
| Functional `input_args[1]` 权重 | 1,754,684 / 1,769,472 | 0.031005859375 |
| Functional `input_args[2]` 偏置 | 1,142 / 1,152 | 1.015625 |
| Functional `output[0]` | 294,834 / 294,912 | 5.037109375 |
| Module `input_args[0]` | 0 / 393,216 | 0 |
| Module `parameters.weight` | 0 / 1,769,472 | 0 |
| Module `parameters.bias` | 0 / 1,152 | 0 |
| Module `output[0]` | 294,237 / 294,912 | 5.03125 |
| `visual.blocks.0.norm1` 输入 | 294,134 / 294,912 | 5.03125 |
| `visual.blocks.0.norm1` 输出 | 293,347 / 294,912 | 5.8125 |
| `language_model.model.layers.0` 的 `hidden_states` | 523,312 / 778,240 | 0.73681640625 |
| `layers.0.linear_attn.in_proj_ba` 输入 | 130,826 / 194,560 | 5.1171875 |
| `layers.0.linear_attn.in_proj_qkvz` 输入 | 130,826 / 194,560 | 5.1171875 |

函数输入、权重、偏置均从 BF16 变为截尾后的 FP16。`Functional.output[0]` 是 FP16，模块回传前再转 BF16，两个输出计数因此不同。模块输出的 Mean 从 `0.01312255859375` 变为 `0.0079345703125`，Norm 从 `219` 变为 `144`。服务查询显示 `mode=patch_truncate_fp16`、`gain=10`、`persistent_writes=0`。

`visual.position_add` 在投影后读取嵌入，`visual.blocks.0.norm1` 是后续可见读点。语言侧检查 `language_model.model.layers.0.Qwen4ExpDecoderLayer` 的 `input_kwargs.hidden_states`，再检查同一层两个线性注意力投影的输入。该模型实际使用 `attn_hyper_connection` 与 `GatedResidual`，没有 `layers.0.input_layernorm` 这个独立模块。配置里列出的候选名不保证运行时存在。

## 4. 首差落在 Attention 时如何排查

若对比工具把 `layers.0.self_attn.attn.Attention.forward.0` 标为首差，先确认本次是否观察到了真实视觉入口。单凭该记录无法把根因归到注意力内核。

1. **检查图片是否到达模型。** 对照 `request.json` 的 `image_url` 与实际 PNG 字节。没有图像载荷或只发占位文本时，编码塔可能没有执行，核对各秩 `hits`。
2. **检查缓存是否复用。** 同图已有 `runner.encoder_cache` 结果时，视觉投影可被跳过。核对两类缓存重置的控制回执，确认本次计数增加、两秩都出现目标卷积。必要时在冷启动后先注入，再发首图。
3. **检查是否取了 Decode。** 同一条长请求的 `step1` 可能只有语言解码。回到图像参与编码的首个 Prefill。本次两包都从各自的原始 `step0` 取数，无需时间偏移。
4. **检查比较顺序。** 对齐 rank、模型版本和调用序号，保留 `mix` 两条事件流。出现顺序不一致时先查路径分叉或漏采。确认函数三个实参的 dtype 都为 FP16，检查模块持久参数及原始输入仍为 BF16。若仅查看模块参数，会漏掉真实函数消费的私有副本。

## 5. 一键核验

在本目录的 Bash 终端复制整个代码块。使用 Python 3 标准库，直接读取两个压缩包，无需解压、安装框架或连接设备。脚本校验摘要、字节数、成员集合、请求、全局首差、下游统计以及安装和清理回执。`changes` 依次表示函数输入、权重、偏置的记录是否改变。预期每秩输出 `[True, True, True]` 和 `hooks=0`，末行输出 `PASS vision.compute_precision`。

```bash
python3 -I -B - <<'PY'
from pathlib import Path
import hashlib, json, tarfile

if not __debug__:
    raise RuntimeError("请勿关闭断言")
op, mode, gain = "vision.compute_precision", "patch_truncate_fp16", 10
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
    assert changes == [True, True, True]
    assert all(x[i]["dtype"] == "torch.bfloat16" and y[i]["dtype"] == "torch.float16" for i in range(3))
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

交付分支 `codex/yellow-unified-dev3102` · [提交 `3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469`](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469) · [单故障目录](https://github.com/spike677/vllm_ascend_op_fi/tree/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16)

把 [archives.json](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/archives.json) 与下列两个包保存在同一目录，在该目录执行 [README](README.md) 中的一键核验。

| 文件直链 | 字节数 | SHA-256 |
|---|---:|---|
| [B_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/B_dump.tar.gz) | 539,986 | `22d06ab414a45d67e0406aa213746c6ab81f9638ef97957a10781d30da4c9fa4` |
| [F_dump.tar.gz](https://github.com/spike677/vllm_ascend_op_fi/raw/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469/release/unified-dev3102/fault16/F_dump.tar.gz) | 560,409 | `34758d9e5b25ff5ac90c8b4674054889ad30f1356ed0360aeaff31f0963efd70` |
