# DemonCATPFI W19 · 视觉算子与宿主命令

[下载 DemonCATPFI-W19-0.5.0.dev2026123102-unified-b6e92bd4e6f1.zip](DemonCATPFI-W19-0.5.0.dev2026123102-unified-b6e92bd4e6f1.zip) · [离线验收与边界](unpacked/README.md) · [使用手册](unpacked/MANUAL.md) · [宿主集成](TOOLREPOSITORY.md) · [故障 16](fault16/README.md) · [故障 32](fault32/README.md)

| 交付物 | SHA-256 |
|---|---|
| ZIP | `b6e92bd4e6f160baab171fe30e85d038b81509fcd8e7e643416c615f9f15edc5` |
| wheel | `258361e09c6894678f6c1f1726919693a64aead305f6675d3fbc972d87ffc8b7` |
| cfe.cnf | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |

[主干源码](https://github.com/spike677/vllm_ascend_op_fi/commit/546404197ac1e727587814779bc43841ee643d3a) 与合一 ZIP 使用同一提交。解压后进入根目录，运行 `sha256sum -c SHA256SUMS` 和 `python3 -I -B reconcile.py`。下列独立证据包放在合一 ZIP 外，冻结产品文件保持原样。

## Qwen4 视觉卷积的 msProbe 对照

每个目录可以单独使用。下载同一行的 B、F 和校验清单，在该目录按 README 运行 Python 标准库校验。两包均取各自进程的原始 `step0`，按同一秩对照。两套基线相同，故障包各自独立。

| 故障目录 | 定位与原理 | 基线 | 冷启动注入 | 校验清单 |
|---|---|---|---|---|
| [#16 低精度误差累积](fault16/) | [README](fault16/README.md) · [注入原理](fault16/INJECTION_LOGIC.md) | [B_dump.tar.gz](fault16/B_dump.tar.gz) | [F_dump.tar.gz](fault16/F_dump.tar.gz) | [archives.json](fault16/archives.json) |
| [#32 输入数据类型强转低精丢失](fault32/) | [README](fault32/README.md) · [注入原理](fault32/INJECTION_LOGIC.md) | [B_dump.tar.gz](fault32/B_dump.tar.gz) | [F_dump.tar.gz](fault32/F_dump.tar.gz) | [archives.json](fault32/archives.json) |

## 黄区 87 待签认

- DeepSeek V4.1-Flash 全权重 DP2×TP4、EP8 关闭融合，分别对 `moe.expert_overflow` 和 `moe.router_round` 核对 AlltoAllV、MC2 的非自逆映射、消费和停注。124 历史服务走 AllGather。
- Muse 1.5 BF16 52 层 TP4 每秩 8Q 对 1KV。`attention.paged_blocksize_tiling` 先跑 3500 token 短对照，换前缀再跑 4800 token 并解码 4 步，核对所有全局层明细与恢复回执。
- A5 仍需实机。保留完整启动、各秩命中和清场记录。
