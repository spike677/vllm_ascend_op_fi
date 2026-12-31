# W19 · Qwen4 视觉首差与停注恢复

2026-12-31 · 124 · Ascend 910B4 双卡 TP2 · 全权重 W4A8 · 真实 PNG · 原生 vLLM 服务

## 实测结论

两项注入在两秩都从 `Functional.conv3d.0.forward` 和 `Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0` 开始出现差异。模块读入原图补丁，持久参数保持逐字节相等。函数接收私有操作数，函数输出转回模块 dtype 后逐元素等于模块输出。清理后，目标输入、权重、偏置、输出和统计均与 B 一致，两个 rank 的 hooks 都为 0。

全局位置按每份完整 `dump.json` 的 data 插入顺序分别枚举 Module 与 Functional，先比对名称，再比全部字段。主样本另对首差之前的两个模块和一个函数的输入输出做逐字节检查。Tensor 与 Triton 有各自的事件流，不并入这两种排序。

先于卷积且 B/F 一致的模块为 `Module.input_norm.FusedMMInputNorm.forward.0`、`Module.visual.input_norm.IdentityInputNorm.forward.0`，函数为 `Functional.interpolate.0.forward`。

| 机理 | 秩 | B / F / R 原始步号 | Module 序位 / 总数 | Functional 序位 / 总数 | 卷积输出变化数 | B/R 变化数 | 清理钩子 |
|---|---|---|---|---|---|---|---|
| #16 降精 | 0 | 0 / 1 / 2 | 3 / 812 | 2 / 539 | 294237 | 0 | 0 |
| #16 降精 | 1 | 0 / 1 / 2 | 3 / 812 | 2 / 539 | 294237 | 0 | 0 |
| #32 输入量化 | 0 | 0 / 3 / 4 | 3 / 812 | 2 / 539 | 265918 | 0 | 0 |
| #32 输入量化 | 1 | 0 / 3 / 4 | 3 / 812 | 2 / 539 | 265918 | 0 | 0 |

## 请求顺序与缓存

主样本 `q1605` 在同一服务发送五次相同的 `/v1/chat/completions` 请求。PNG SHA-256 为 `ff724b9768113616b5f6265d58b92706c19ab397dcd6128f08b682074e3c66b8`。temperature=0、seed=42、max_tokens=1，每次只执行该请求的第一个 Prefill。原生探针按进程连续编号，B 在 step0，#16 的 F、R 在 step1、step2，#32 的 F、R 在 step3、step4，后者复用同一个 B。所有原始路径保留。

注入与清理两侧均收到 reset_prefix_cache 和 reset_encoder_cache 回执。各秩本地编码缓存已清空，五步均记录真实卷积。每项查询各秩命中一次，首读者为 `visual.position_add`，失败与拒绝均为 0。停注校验了本地字节、所有权、绑定、租约和钩子。

为独立复核原始 step0，另开两个冷启动窗口，先注入再发送第一条图像请求。对照主样本 step0，两个新窗口的 step0 均命中对应首差，清理后在各自 step1 恢复。另有一次首次请求前依次装卸两项的冷启动检查，只有该检查的停注后首请求在原始 step0，之前命中数为 0。发生实际命中后的恢复以同进程 R 为准。

| 原始窗口 | 类别 | 秩 | F 步号 | R 步号 | B/F 卷积输出变化 | B/R 卷积输出变化 |
|---|---|---|---|---|---|---|
| q1606.tar.gz | #16 降精 | 0 | 0 | 1 | 294237 | 0 |
| q1606.tar.gz | #16 降精 | 1 | 0 | 1 | 294237 | 0 |
| q1306.tar.gz | #32 输入量化 | 0 | 0 | 1 | 265918 | 0 |
| q1306.tar.gz | #32 输入量化 | 1 | 0 | 1 | 265918 | 0 |
| q1906.tar.gz | 先装卸再首读 | 0 | 未发请求 | 0 | 无 | 0 |
| q1906.tar.gz | 先装卸再首读 | 1 | 未发请求 | 0 | 无 | 0 |

独立装卸窗口 rank 0 对照另一进程的 B 时，首个后续统计差异在 `Module.language_model.model.layers.1.linear_attn.in_proj_ba.AscendMergedColumnParallelLinear.forward.0` 和 `Functional.linear.117.forward`。本次恢复结论限定在所列观测点，不外推到全模型的每条统计记录。

独立装卸窗口 rank 1 对照另一进程的 B 时，首个后续统计差异在 `Module.language_model.model.layers.1.linear_attn.in_proj_ba.AscendMergedColumnParallelLinear.forward.0` 和 `Functional.linear.117.forward`。本次恢复结论限定在所列观测点，不外推到全模型的每条统计记录。

## 张量误差与传播

误差以 FP32 做绝对差，均值以 FP64 归约，变化数按非零差计算。逐字节相等另核对 dtype、形状和连续字节。Module.input、Module.output 分别取 input_args[0] 和 output[0]，Functional 的输入、权重、偏置依次取 input_args[0..2]。

`stack.json` 指向 `/vllm-workspace/vllm/vllm/models/qwen4_exp/amd/model.py` 的 184 至 345 行。该文件来自实际 Ascend 运行镜像，路径中的目录名沿用上游源码。[结构记录](decoder.json) 对应 SHA-256 `4c4b686cf97d2c5256a2305602d8b585a9f9b60e3a7eac6e0b7d91b2b3fb737e`。

真实传播经过 `visual.blocks.0.norm1`，进入 `language_model.model.layers.0.Qwen4ExpDecoderLayer` 的 hidden_states，并传至 `linear_attn.in_proj_ba` 与 `linear_attn.in_proj_qkvz`。此模型第 0 层采用 GatedResidual 与分组归一化，实采命名空间中没有 `language_model.model.layers.0.input_layernorm`。该名称没有实测值。

### #16 降精 · rank 0

| 节点 | 形状 | B → F | B/F 变化数 | 最大绝对差 | 平均绝对差 | B/R 变化数 | B/R 最大差 |
|---|---|---|---|---|---|---|---|
| Module.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 0 / 393216 | 0 | 0 | 0 | 0 |
| Module.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Module.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.input | 256×3×2×16×16 | bfloat16 → float16 | 386342 / 393216 | 0.4921875 | 0.15951049 | 0 | 0 |
| Functional.weight | 1152×3×2×16×16 | bfloat16 → float16 | 1754684 / 1769472 | 0.031005859 | 0.0013741032 | 0 | 0 |
| Functional.bias | 1152 | bfloat16 → float16 | 1142 / 1152 | 1.015625 | 0.048938594 | 0 | 0 |
| Functional.output | 256×1152×1×1×1 | bfloat16 → float16 | 294834 / 294912 | 5.0371094 | 0.086526255 | 0 | 0 |
| Module.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 294237 / 294912 | 5.03125 | 0.08652763 | 0 | 0 |
| norm1.input | 256×1×1152 | bfloat16 → bfloat16 | 294134 / 294912 | 5.03125 | 0.086527636 | 0 | 0 |
| norm1.output | 256×1×1152 | bfloat16 → bfloat16 | 293347 / 294912 | 5.8125 | 0.071761662 | 0 | 0 |
| decoder.hidden_states | 95×8192 | bfloat16 → bfloat16 | 523312 / 778240 | 0.73681641 | 0.025917207 | 0 | 0 |
| in_proj_ba.input | 95×2048 | bfloat16 → bfloat16 | 130826 / 194560 | 5.1171875 | 0.18830092 | 0 | 0 |
| in_proj_qkvz.input | 95×2048 | bfloat16 → bfloat16 | 130826 / 194560 | 5.1171875 | 0.18830092 | 0 | 0 |

### #16 降精 · rank 1

| 节点 | 形状 | B → F | B/F 变化数 | 最大绝对差 | 平均绝对差 | B/R 变化数 | B/R 最大差 |
|---|---|---|---|---|---|---|---|
| Module.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 0 / 393216 | 0 | 0 | 0 | 0 |
| Module.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Module.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.input | 256×3×2×16×16 | bfloat16 → float16 | 386342 / 393216 | 0.4921875 | 0.15951049 | 0 | 0 |
| Functional.weight | 1152×3×2×16×16 | bfloat16 → float16 | 1754684 / 1769472 | 0.031005859 | 0.0013741032 | 0 | 0 |
| Functional.bias | 1152 | bfloat16 → float16 | 1142 / 1152 | 1.015625 | 0.048938594 | 0 | 0 |
| Functional.output | 256×1152×1×1×1 | bfloat16 → float16 | 294834 / 294912 | 5.0371094 | 0.086526255 | 0 | 0 |
| Module.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 294237 / 294912 | 5.03125 | 0.08652763 | 0 | 0 |
| norm1.input | 256×1×1152 | bfloat16 → bfloat16 | 294134 / 294912 | 5.03125 | 0.086527636 | 0 | 0 |
| norm1.output | 256×1×1152 | bfloat16 → bfloat16 | 293347 / 294912 | 5.8125 | 0.071761662 | 0 | 0 |
| decoder.hidden_states | 95×8192 | bfloat16 → bfloat16 | 523312 / 778240 | 0.73681641 | 0.025917207 | 0 | 0 |
| in_proj_ba.input | 95×2048 | bfloat16 → bfloat16 | 130826 / 194560 | 5.1171875 | 0.18830092 | 0 | 0 |
| in_proj_qkvz.input | 95×2048 | bfloat16 → bfloat16 | 130826 / 194560 | 5.1171875 | 0.18830092 | 0 | 0 |

### #32 输入量化 · rank 0

| 节点 | 形状 | B → F | B/F 变化数 | 最大绝对差 | 平均绝对差 | B/R 变化数 | B/R 最大差 |
|---|---|---|---|---|---|---|---|
| Module.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 0 / 393216 | 0 | 0 | 0 | 0 |
| Module.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Module.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 364688 / 393216 | 0.03125 | 0.010374057 | 0 | 0 |
| Functional.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Functional.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 265918 / 294912 | 0.10229492 | 0.0060885968 | 0 | 0 |
| Module.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 265918 / 294912 | 0.10229492 | 0.0060885968 | 0 | 0 |
| norm1.input | 256×1×1152 | bfloat16 → bfloat16 | 264090 / 294912 | 0.1027832 | 0.0060887008 | 0 | 0 |
| norm1.output | 256×1×1152 | bfloat16 → bfloat16 | 275084 / 294912 | 0.42578125 | 0.0082530865 | 0 | 0 |
| decoder.hidden_states | 95×8192 | bfloat16 → bfloat16 | 520816 / 778240 | 0.54541016 | 0.010095421 | 0 | 0 |
| in_proj_ba.input | 95×2048 | bfloat16 → bfloat16 | 130211 / 194560 | 5.1367188 | 0.080138896 | 0 | 0 |
| in_proj_qkvz.input | 95×2048 | bfloat16 → bfloat16 | 130211 / 194560 | 5.1367188 | 0.080138896 | 0 | 0 |

### #32 输入量化 · rank 1

| 节点 | 形状 | B → F | B/F 变化数 | 最大绝对差 | 平均绝对差 | B/R 变化数 | B/R 最大差 |
|---|---|---|---|---|---|---|---|
| Module.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 0 / 393216 | 0 | 0 | 0 | 0 |
| Module.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Module.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.input | 256×3×2×16×16 | bfloat16 → bfloat16 | 364688 / 393216 | 0.03125 | 0.010374057 | 0 | 0 |
| Functional.weight | 1152×3×2×16×16 | bfloat16 → bfloat16 | 0 / 1769472 | 0 | 0 | 0 | 0 |
| Functional.bias | 1152 | bfloat16 → bfloat16 | 0 / 1152 | 0 | 0 | 0 | 0 |
| Functional.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 265918 / 294912 | 0.10229492 | 0.0060885968 | 0 | 0 |
| Module.output | 256×1152×1×1×1 | bfloat16 → bfloat16 | 265918 / 294912 | 0.10229492 | 0.0060885968 | 0 | 0 |
| norm1.input | 256×1×1152 | bfloat16 → bfloat16 | 264090 / 294912 | 0.1027832 | 0.0060887008 | 0 | 0 |
| norm1.output | 256×1×1152 | bfloat16 → bfloat16 | 275084 / 294912 | 0.42578125 | 0.0082530865 | 0 | 0 |
| decoder.hidden_states | 95×8192 | bfloat16 → bfloat16 | 520816 / 778240 | 0.54541016 | 0.010095421 | 0 | 0 |
| in_proj_ba.input | 95×2048 | bfloat16 → bfloat16 | 130211 / 194560 | 5.1367188 | 0.080138896 | 0 | 0 |
| in_proj_qkvz.input | 95×2048 | bfloat16 → bfloat16 | 130211 / 194560 | 5.1367188 | 0.080138896 | 0 | 0 |

## 另一张图像的统计精度边界

首轮 `q1603` 的 #32 在卷积输入和输出上都有真实变化，但 BF16 摘要的 Max、Min、Mean、Norm 相同。单看 JSON 的首差会落在后面的 LayerNorm。该轮原始包完整保留。主样本使用仓内 fixture_images 的首张 PNG，首差可分别通过 JSON 字段和张量独立核验。

| 机理 | 秩 | 仅统计首个模块 | 仅统计首个函数 | 卷积输入变化 | 模块输出变化 |
|---|---|---|---|---|---|
| #16 降精 | 0 | Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0 | Functional.conv3d.0.forward | 388464 | 294483 |
| #16 降精 | 1 | Module.visual.patch_embed.proj.AscendConv3dLayer.forward.0 | Functional.conv3d.0.forward | 388464 | 294483 |
| #32 输入量化 | 0 | Module.visual.blocks.0.norm1.LayerNorm.forward.0 | Functional.layer_norm.0.forward | 371978 | 227081 |
| #32 输入量化 | 1 | Module.visual.blocks.0.norm1.LayerNorm.forward.0 | Functional.layer_norm.0.forward | 371978 | 227081 |

日志中部分 Triton 整数索引算子的 Max/Min 不受当前 NPU 后端支持。报告使用的各浮点节点均保存了原始张量。未以生成文本是否改变代替算子命中。

## 原始包与复核

[Prefill 对照索引](PREFILL_INDEX.csv) 逐秩列出 B/F/R、进程步号、请求内步号及统计与构图文件摘要。

各 tar.gz 包含未经修改的 dump_config.json、dump/step*/rank*/dump.json、construct.json、命名张量、请求、启动环境及控制回执。`statistics-original.zip` 单独收集全部原始统计与构图 JSON、配置、首条请求、启动及退出记录，每个文件与 tar.gz 核验字节一致。

| 原始包 | dump / construct 对数 | 字节数 | SHA-256 |
|---|---|---|---|
| `q1605.tar.gz` | 10 | 307,037,908 | `a5b865b60a582ebcaf8ff6d660295ff38f302eae26f1ef826acf43dd36ae7d83` |
| `q1606.tar.gz` | 4 | 120,738,595 | `49ba710eb9f7f230ad55145dd771db84b8a302756ff197f4594f536e07542f57` |
| `q1306.tar.gz` | 4 | 124,266,650 | `eac2e6cff79ebc46ea135ad39274abef420a559d539904dee44b0bb7dc85032f` |
| `q1603.tar.gz` | 10 | 307,408,220 | `059b6299ffa4f0b94486aa057efb0e01e689b389fa82ebb71b3b9723ed06257f` |
| `q1906.tar.gz` | 2 | 62,265,904 | `a034d2a19acf686a348daca81e18150d9870f94f60328eeb7f2ecea64bf27986` |

在原始证据目录用已装 CPU PyTorch 的 Python 3.11 或更高版本执行 `python -B verify.py`，并用 `sha256sum -c SHA256SUMS` 复核压缩包。比对程序只读归档流，以 weights_only=True 在 CPU 上读取命名张量，按 runs.json 重算并逐字节核对 measurement.json。合一发布包只携带报告、比对脚本、配置索引和摘要，原始数据留在督导 outputs。

探针由 [Ascend/msprobe 源码](https://github.com/Ascend/msprobe/tree/59a5ed8eac0b895d6a55384b18674cfcd613e552) 构建，版本 27.0.0。vLLM 通过 `--additional-config` 的 `dump_config_path` 启动，采用 level=mix、task=statistics、extra_info=true 与关键 tensor_list。未加载私有插件。

产品 wheel SHA-256 为 `258361e09c6894678f6c1f1726919693a64aead305f6675d3fbc972d87ffc8b7`。

msProbe wheel SHA-256 为 `ab78cfb35159ff7d4c0ee683688583eb2812a435ed0798787d98dfb3ad3bcfce`。
