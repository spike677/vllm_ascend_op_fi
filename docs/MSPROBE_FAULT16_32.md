# W19｜Qwen4 视觉入口的 #16 与 #32 故障定位

黄区复核与定位分析用 · `0.5.0.dev2026123102` · 2026-12-31 · 124 服务器 Ascend 910B4（NPU 2、5，TP2）· Qwen4 全权重 W4A8

[下载原始统计 ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/refs/heads/codex/yellow-unified-dev3102/release/unified-dev3102/msprobe-fault16-32/statistics-original.zip) · [逐秩步号索引](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/msprobe-fault16-32/PREFILL_INDEX.csv) · [实测报告](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/msprobe-fault16-32/MSPROBE_16_32_REPORT.md) · [交付校验清单](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/msprobe-fault16-32/SHA256SUMS)

**最快的定位办法**是固定同一个 rank，先比 `q1605/dump/step0` 与 `q1606/dump/step0` 看 #16，再用同一个 B 与 `q1306/dump/step0` 看 #32。两组的首个函数差异都在 `Functional.conv3d.0.forward`，首个模块差异都在 `Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0`。区分两种原因时看函数的第二、第三个操作数。#16 的权重和偏置参与降精，#32 的两者均与基线一致。

## 1. 从 8 月母表定位故障根因

行号沿用 [8 月 41 行母表](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/unpacked/august.tsv)。两项都绑定 `image_patches`（`PATCH`），在相同的真实投影处模拟不同的数值损失。B 表示未注入基线，F 表示已注入且有命中的请求，R 表示清理成功后重新执行编码塔的恢复请求。

| 母表行与名称 | 精准机理与宿主短名 | 数值误差从哪里产生 | 本次注入如何复现 |
|---|---|---|---|
| #16 低精度误差累积 | `vision.compute_precision` · `pfi_vision_compute_precision` | 卷积的每个输出通道都要对多项输入与权重乘积求和，再加偏置。操作数的低精度表示、截尾以及乘加中的舍入都可能引入局部误差。后续层继续消费带误差的结果，偏差可能累积、放大或抵消。 | `patch_truncate_fp16` 将输入、权重和偏置各自转为 FP16，按本次默认强度 10 清除有限值的 10 位小数尾数，三者一起进入真实卷积。 |
| #32 输入数据类型强转低精丢失 | `vision.input_quant` · `pfi_vision_input_quant` | 激活进入算子前强转为更窄的格式，相邻值可能舍入到同一可表示值。转回原 dtype 也无法补回已经丢掉的有效位。 | `patch_input_e4m3fn` 只对输入执行 `BF16 → FP32 → float8_e4m3fn → FP32 → BF16` 往返。E4M3FN 有 3 位小数尾数，权重和偏置直接沿用原值。 |

对单个输出元素，忽略高阶项时，输入误差贡献约为 `Σ(w·Δx)`。#16 还会带入 `Σ(x·Δw) + Δb`，#32 的 `Δw`、`Δb` 为零。这里的 #16 使用受控截尾来放大可观测误差，单独把 BF16 转成 FP16 并不必然损失尾数。采集能证明函数收到的操作数及返回值，不能从这份数据推断芯片内每一次乘加的累加器位宽。#32 的函数输入仍显示 `torch.bfloat16`，判断时要同时看数值。

## 2. 精确注入点、首读者与清理闭环

本次使用原生 `vllm serve`、`--enforce-eager`、异步调度和前缀缓存，向 `/v1/chat/completions` 发送含 PNG 的真实图文请求。探针使用 `level="mix"`、`task="statistics"`、`extra_info=true`，另按 `statistics.tensor_list` 保存关键张量。主窗口使用相同图片、`temperature=0`、`seed=42`、`max_tokens=1`。每条请求只需首个 Prefill 就能得到一个输出 token。

1. **模块入口**。图像经视觉预处理进入 `visual.patch_embed.proj`。本次 `AscendConv3dLayer.forward` 接收 BF16 补丁 `[256,3,2,16,16]`，权重为 `[1152,3,2,16,16]`，偏置为 `[1152]`。这些是本次实测形状。msProbe 的 Module 前置观测记录原始输入和持久参数。
2. **模块内部的实际卷积**。在 `forward` 内的 `_forward_conv` 调用边上，`PatchCall` 读取模块当前的 `stride / padding / dilation / groups`，按契约构造本次调用专用的操作数。调用时解析 `torch.nn.functional.conv3d`，将 `op.inputs, op.weight, op.bias` 三项完整交给真实函数。没有给模块参数重新赋值，也没有向其存储原址写回。#32 复用只读的原权重和偏置。
3. **两种探针视角**。调用保留 msProbe 包装后的 `F.conv3d`，不依赖包装前函数的对象身份。Functional 记录真正参与卷积的操作数和卷积原始输出。返回模块时结果转回原输入 dtype，所以 Module 记录原输入和已改变的输出。#16 要先将函数输出转回 BF16 再与模块输出比较。
4. **真实首读者**。卷积结果展平成补丁序列。在同一次视觉塔调用内，核对位置加法 `aten.add.Tensor` 的左操作数与投影输出共享对应存储、字节相同，右操作数与本次位置嵌入匹配。服务回执将该读边记为 `visual.position_add`。`visual.blocks.0.norm1` 是紧随其后的可观测模块，核对它的输入、输出以确认影响继续向下传播。
5. **注入与恢复**。在服务边界排空请求，装钩或停注卸钩时自动执行 `reset_prefix_cache` 和 `reset_encoder_cache`，逐秩核对 `runner.encoder_cache` 与前缀缓存失效。每项先查询命中与首读者，再 `clean`，确认本秩字节核验通过且 `hooks / bindings / owners / leases` 均归零。用同图再发 R 并检查卷积节点重新出现，避免把复用缓存当成数值恢复。

主窗口 #16 使用容器 `dcat`，#32 使用宿主 CFE 对应的 registry 命令。两者在 rank 0、1 各命中一次，失败与拒绝均为 0。对照 [服务回执](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/unpacked/checks/windows.json) 中 `q1605.cycles` 的 `reader`、`hits`、`encoder_reset`、`prefix_reset`、`bytes_verified` 及 `hooks`。ZIP 中的 `cleanup.json` 记录容器和设备退出状态，钩子数应查服务回执。

实现依据见 W19 的 [操作数构造](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/service_visual_ops.py)、[投影与首读者](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/service_visual_read.py)、[模块绑定](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/fault_injection/b3/service_visual.py) 和 [缓存控制](https://github.com/spike677/vllm_ascend_op_fi/blob/546404197ac1e727587814779bc43841ee643d3a/dcatpfi_tools/service_encoder.py)。

## 3. mix 首差、传播与恢复实测

### 如何判断全局首差

在同一 rank 内，按每份 `dump.json` 的 `data` **原始插入顺序**分别遍历 `Functional.` 与 `Module.` 两条事件流。保留调用序号，先核对事件名与顺序，再比较输入、关键字参数、参数及输出记录。有原始张量时，即使统计相同也要核对张量。不要按名称重排、预先筛掉前序节点或将两个命名空间拼成一个排名。

| 观测范围 | 在本次注入边界预期的首差 | 主样本两秩实测（从 1 开始） | 已核对相等的前序节点 |
|---|---|---|---|
| 函数级 | `Functional.conv3d.0.forward` | 第 2 / 539 个 | `Functional.interpolate.0.forward` |
| 模块级 | `Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0` | 第 3 / 812 个 | `Module.input_norm.FusedMMInputNorm.forward.0`、`Module.visual.input_norm.IdentityInputNorm.forward.0` |

第一个**出现差异的事件**可以是流中的第二或第三个事件。主样本这三个前序节点各核验了输入与输出张量。以下数值在两秩各自复现，主窗口和独立原始 step0 对照一致。表内为**每秩**变化元素数，按数值转 FP32 后绝对差非零计数，未把两秩相加。逐字节还原另核对 dtype、形状和连续字节。

### 卷积边界

| 观测字段 | 元素总数 | #16 B/F 变化 | #32 B/F 变化 | 两项 B/R 变化 |
|---|---:|---:|---:|---:|
| Functional `input_args[0]` 输入 | 393,216 | 386,342 | 364,688 | 0 |
| Functional `input_args[1]` 权重 | 1,769,472 | 1,754,684 | 0 | 0 |
| Functional `input_args[2]` 偏置 | 1,152 | 1,142 | 0 | 0 |
| Functional `output[0]` | 294,912 | 294,834 | 265,918 | 0 |
| Module `input_args[0]` | 393,216 | 0 | 0 | 0 |
| Module `parameters.weight` | 1,769,472 | 0 | 0 | 0 |
| Module `parameters.bias` | 1,152 | 0 | 0 | 0 |
| Module `output[0]` | 294,912 | **294,237** | **265,918** | **0** |

#16 的函数输出是 FP16，模块输出是 BF16，所以两种输出的变化数不同。逐步核验 `Functional.output[0].to(Module.output[0].dtype)` 等于 `Module.output[0]`。模块输出最大绝对差分别为 **5.03125** 和 **0.102294921875**。两种机理清理后目标层输入、权重、偏置及输出均与 B 逐字节相等，两秩 `hooks == 0`。

### 下游传播

位置加法读取扰动后，差异经过视觉块和多模态特征合入，进入解码层。以下为选取的观测点，最后两项为同一层的两个投影输入。

| 观测点 | #16 B/F 变化 | #32 B/F 变化 | 两项 B/R 变化 |
|---|---:|---:|---:|
| `visual.blocks.0.norm1` 输入 | 294,134 | 264,090 | 0 |
| `visual.blocks.0.norm1` 输出 | 293,347 | 275,084 | 0 |
| `language_model.model.layers.0` 的 `input_kwargs.hidden_states` | 523,312 | 520,816 | 0 |
| `layers.0.linear_attn.in_proj_ba` 输入 | 130,826 | 130,211 | 0 |
| `layers.0.linear_attn.in_proj_qkvz` 输入 | 130,826 | 130,211 | 0 |

本镜像第 0 层为 `Qwen4ExpDecoderLayer`，使用 `attn_hyper_connection` 和 `GatedResidual`。实际定义与调用栈中没有该层的 `input_layernorm` 模块。`dump_config.json` 中的候选过滤名不会凭空产生执行事件。以 [解码层结构与源码摘要](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/msprobe-fault16-32/decoder.json) 及上述实有读点为准。恢复结论限于已核验的节点。

## 4. 误定位排查

### 首差只出现在 Attention 时

排查这两项视觉故障时，如果首个可见变化落到 `layers.0.self_attn.attn.Attention.forward.0`，先暂停对 Attention 内核的归因。该节点处在视觉注入边界之后。它最多说明采到的序列在此处已不同，不能证明本次图像投影被命中。依次检查三件事。

| 常见原因 | 如何从现场证据判别 | 复采办法 |
|---|---|---|
| ① 未携带对应多模态载荷 | 检查 `messages[].content` 是否有有效的 `image_url`，是否把图片变成纯文本占位符。若视觉塔无记录、各秩 `hits=0`，本次没有取得视觉故障样本。 | 重新发送可解码的真实图像。固定图片字节、提示词、预处理及采样参数，逐秩查询命中后再比较。 |
| ② 同图命中未失效的 `runner.encoder_cache` | 请求中有图，但本轮缺少投影与位置加法，命中计数没有增长。检查注入和清理回执中两种缓存的失效记录。 | 核实服务排空、`reset_encoder_cache` 和 `reset_prefix_cache` 均成功。必要时独立冷启动同图首请求。保留正式前缀缓存与异步调度设置。 |
| ③ 误取同一条请求的 Decode | 长生成请求的第 2 次调度可能已是 Decode，只有语言模型执行，图像在之前的 Prefill 已编码。 | 用请求时序、输入 token 和视觉事件确定首个 Prefill。优先用单 token 输出隔离。进程文件夹 `step1` 也可能对应下一条请求的首个 Prefill，不能只按目录名判定。 |

若三项都排除，再查两份数据是否来自同一模型、同一 rank 和同一次调用序号，是否缺少 `mix` 的一条事件流。只有模块输出变化而看不到函数操作数时，先确认探针覆盖函数边界，避免凭模块名推断三项操作数都发生了变化。

### q1603 的 #32 为什么会晚一层

该窗口使用另一张图片。B 与 F 的卷积输入经过 E4M3FN 往返后，**每秩 371,978 个输入值、227,081 个模块输出值**发生变化。BF16 摘要的 `Max / Min / Mean / Norm` 却分别相同。例如模块输出的这四个字段在两端均为 `3.484375 / -3.1875 / 0.011474609375 / 276`。仅用 JSON 统计扫描时，首差落在 `Functional.layer_norm.0.forward` 和 `Module.visual.blocks.0.norm1.LayerNorm.forward.0`。这是摘要分辨率的限制，无法据此把根因改判到 LayerNorm。

1. 先检查目标事件的 `data_name`。原始张量在取证端的各窗口 `.tar.gz` 内，按相同 rank、事件名和字段定位。只下载统计 ZIP 时无法从四个聚合值逆推逐元素变化数。
2. 有原始包时，用 CPU PyTorch 的 `torch.load(..., map_location="cpu", weights_only=True)` 读取相应张量。核对形状、dtype 和有限性。`d = (B.float() - F.float()).abs()`，以 `torch.count_nonzero(d)`、`d.max()`、`d.double().mean()` 判断变化。对 B/R 另比对同 dtype、同形状下的 `contiguous().view(torch.uint8)`。不要用两个序列化容器的文件哈希代替张量字节比较。
3. 黄区可查 [逐秩张量测量结果](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/unpacked/msprobe/measurement.json) 的 `results`、`cold` 和 `other_images`，以及 [复算脚本](https://github.com/spike677/vllm_ascend_op_fi/blob/codex/yellow-unified-dev3102/release/unified-dev3102/unpacked/msprobe/verify.py)。若有权限访问督导端完整 `outputs/w19-msprobe-16-32-20261231/`，在该目录以 Python 3.11+ 和 CPU PyTorch 执行 `python3 -B verify.py`。程序读取五份原始归档并复核 `measurement.json`。仅持本次交付的 JSON 包时，用下一节的统计核验即可。

## 5. 文件、步号与一键校验

### 补充目录

交付分支 `codex/yellow-unified-dev3102` 的 `release/unified-dev3102/msprobe-fault16-32/` 与冻结的 `unpacked/` 并列。分析只需下载补充目录，原 W19 合一 ZIP 与解包树均保持发布原样。

| 文件 | 用法 |
|---|---|
| `README.md` | 本说明，含判据和可直接运行的检查命令 |
| `statistics-original.zip` | 7,408,289 字节，约 7.06 MiB，含 80 个原始 JSON 文件 |
| `PREFILL_INDEX.csv` | 30 条记录，按阶段、窗口、秩、进程步号和请求内步号定位，并提供配置、启动、统计和构图摘要 |
| `MSPROBE_16_32_REPORT.md` | 逐秩误差、恢复结果、窗口摘要及原始张量包哈希 |
| `decoder.json` | 报告引用的实际解码器结构、成员、行号和源码 SHA-256 |
| `SHA256SUMS` | 校验本目录其余五个文件 |

ZIP 中每个窗口均有 `dump_config.json`、`launch.json`、`request0.json` 和 `cleanup.json`。同一窗口的各步、各秩共用一份配置。`<窗口>/dump/step<进程步号>/rank<秩>/` 中各有一份 `dump.json` 和 `construct.json`。五个窗口共 15 个进程步、两个秩，即 **30 份统计、30 份构图、5 份配置和 15 份其他记录**。`construct.json` 用于还原调用关系，首差按 `dump.json` 的 `data` 顺序判断。

### B / F / R 步号表

`request_prefill_index=0` 表示每次被比较的请求都取首个 Prefill。`raw_step` 是探针在该进程内的连续编号。索引的 `path` 可直接在 ZIP 内定位，`archive` 是完整取证端的来源包名。两秩各自比较，不跨秩配对。

| 窗口 | B | F | R | 适用范围 |
|---|---|---|---|---|
| `q1605` 主窗口 | step0 | #16 step1，#32 step3 | #16 step2，#32 step4 | 同实例五次同图请求，两项共用 B。先验证这一组，再看独立首请求。 |
| `q1606` 冷启动 | 借用 q1605 step0 | #16 step0 | step1 | 先注入再发送首图，实际命中后清理，再发同图。 |
| `q1306` 冷启动 | 借用 q1605 step0 | #32 step0 | step1 | 与上一行使用同一份基线和图片，单独验证输入降精。 |
| `q1603` 另一张图 | 本窗口 step0 | #16 step1，#32 step3 | #16 step2，#32 step4 | 仅与自身 B 比。#32 在目标处的四统计量相同，见第 4 节。 |
| `q1906` 首读前装卸 | 对照 q1605 step0 | 未发故障请求 | 仅有装卸后 step0 | 两项均在首次请求前完成装卸，先前命中数为 0。早期节点与目标卷积一致，更下游有跨进程统计差异。此窗口不能代替实际命中后的 R。 |

### 一键校验

在补充目录执行。第一行对照本次归档的固定摘要，第二行校验配套文件，第三行测试 ZIP 全部条目的 CRC。需要 GNU coreutils 和 Python 3 标准库。

```bash
printf '%s  %s\n' '32d9ae89e388e2568875ce90634e7ab952e11d38b4ce475790d5386f69af48af' 'statistics-original.zip' | sha256sum -c - &&
sha256sum -c SHA256SUMS &&
python3 -I -B -m zipfile -t statistics-original.zip
```

以下命令只用 Python 3 标准库，不需要 NPU、PyTorch 或解压目录。它逐项校验索引和 80 份 JSON，再按原始顺序复核主样本、独立 step0、清理后目标统计及 q1603 的舍入现象。预期最后输出 `PASS`。它只核验统计记录，逐元素数和服务钩子另查第 2 至 4 节的回执。

```bash
python3 -I -B - <<'PY'
import csv, hashlib, json, zipfile
from pathlib import Path

p = Path("statistics-original.zip")
sha = lambda b: hashlib.sha256(b).hexdigest()
assert sha(p.read_bytes()) == "32d9ae89e388e2568875ce90634e7ab952e11d38b4ce475790d5386f69af48af"
with open("PREFILL_INDEX.csv", encoding="utf-8-sig", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == len({r["path"] for r in rows}) == 30
M = "Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0"
F = "Functional.conv3d.0.forward"
N = "Module.visual.blocks.0.norm1.LayerNorm.forward.0"
L = "Functional.layer_norm.0.forward"
tags = {"q1605", "q1606", "q1306", "q1603", "q1906"}

def first(b, f, prefix):
    left = [k for k in b if k.startswith(prefix)]
    right = [k for k in f if k.startswith(prefix)]
    for x, y in zip(left, right):
        assert x == y, (x, y)
        if b[x] != f[y]:
            return x
    raise AssertionError(("no difference", prefix))

with zipfile.ZipFile(p) as z:
    expected = {t + "/" + n + ".json" for t in tags
                for n in ("dump_config", "launch", "request0", "cleanup")}
    for r in rows:
        tag = r["archive"].split(".")[0]
        root = tag + "/"
        path = root + "dump/step" + r["raw_step"] + "/rank" + r["rank"] + "/"
        assert r["request_prefill_index"] == "0" and path == r["path"]
        for n in ("dump", "construct"):
            key = path + n + ".json"
            expected.add(key)
            assert sha(z.read(key)) == r[n + "_sha256"]
        assert sha(z.read(root + "dump_config.json")) == r["config_sha256"]
        assert sha(z.read(root + "launch.json")) == r["launch_sha256"]
    assert len(z.namelist()) == len(expected) == 80 and set(z.namelist()) == expected
    for key in expected:
        json.loads(z.read(key))

    def load(tag, step, rank):
        key = f"{tag}/dump/step{step}/rank{rank}/dump.json"
        doc = json.loads(z.read(key))
        assert (doc["level"], doc["task"]) == ("mix", "statistics")
        return doc["data"]

    for rank in (0, 1):
        b = load("q1605", 0, rank)
        for row, tag, fi, ri in [(16, "q1605", 1, 2), (32, "q1605", 3, 4),
                                 (16, "q1606", 0, 1), (32, "q1306", 0, 1)]:
            f, r = load(tag, fi, rank), load(tag, ri, rank)
            assert first(b, f, "Functional.") == F and first(b, f, "Module.") == M
            assert b[M]["input_args"] == f[M]["input_args"]
            assert b[M]["parameters"] == f[M]["parameters"]
            assert b[M]["output"][0] != f[M]["output"][0]
            changed = [b[F]["input_args"][i] != f[F]["input_args"][i] for i in range(3)]
            assert changed == [True, row == 16, row == 16]
            assert b[M] == r[M] and b[F] == r[F]
            print(tag, rank, row, changed, "target restored")
        clean = load("q1906", 0, rank)
        assert all(clean[k] == b[k] for k in (M, F))
        x, y = load("q1603", 0, rank), load("q1603", 3, rank)
        assert x[F] == y[F] and x[M] == y[M]
        assert first(x, y, "Functional.") == L and first(x, y, "Module.") == N
print("PASS")
PY
```

## 交付提交与原始包校验值

[交付补充提交 2270887e29f86662d586d8ab26014acc24579384](https://github.com/spike677/vllm_ascend_op_fi/commit/2270887e29f86662d586d8ab26014acc24579384) · [查看该提交的统计包](https://github.com/spike677/vllm_ascend_op_fi/blob/2270887e29f86662d586d8ab26014acc24579384/release/unified-dev3102/msprobe-fault16-32/statistics-original.zip) · [直接下载该提交的 ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/2270887e29f86662d586d8ab26014acc24579384/release/unified-dev3102/msprobe-fault16-32/statistics-original.zip)

- 分支为 `codex/yellow-unified-dev3102`，仓内路径为 `release/unified-dev3102/msprobe-fault16-32/statistics-original.zip`。
- `statistics-original.zip` 的 SHA-256 为 `32d9ae89e388e2568875ce90634e7ab952e11d38b4ce475790d5386f69af48af`。
