# DemonCATPFI W19 · 视觉算子与宿主命令

[下载 DemonCATPFI-W19-0.5.0.dev2026123102-unified-b6e92bd4e6f1.zip](DemonCATPFI-W19-0.5.0.dev2026123102-unified-b6e92bd4e6f1.zip) · [离线验收与边界](unpacked/README.md) · [使用手册](unpacked/MANUAL.md) · [宿主集成](TOOLREPOSITORY.md) · [Qwen4 实测](unpacked/msprobe/MSPROBE_16_32_REPORT.md)

| 交付物 | SHA-256 |
|---|---|
| ZIP | `b6e92bd4e6f160baab171fe30e85d038b81509fcd8e7e643416c615f9f15edc5` |
| wheel | `258361e09c6894678f6c1f1726919693a64aead305f6675d3fbc972d87ffc8b7` |
| cfe.cnf | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |

[主干源码](https://github.com/spike677/vllm_ascend_op_fi/commit/546404197ac1e727587814779bc43841ee643d3a) 与合一 ZIP 使用同一提交。解压后进入根目录，运行 `sha256sum -c SHA256SUMS` 和 `python3 -I -B reconcile.py`。原始探针数据独立保存在督导归档，交付仓只含报告与复算资料。

## 黄区 87 待签认

- DeepSeek V4.1-Flash 全权重 DP2×TP4、EP8 关闭融合，分别对 `moe.expert_overflow` 和 `moe.router_round` 核对 AlltoAllV、MC2 的非自逆映射、消费和停注。124 历史服务走 AllGather。
- Muse 1.5 BF16 52 层 TP4 每秩 8Q 对 1KV。`attention.paged_blocksize_tiling` 先跑 3500 token 短对照，换前缀再跑 4800 token 并解码 4 步，核对所有全局层明细与恢复回执。
- A5 仍需实机。保留完整启动、各秩命中和清场记录。
## W19 另附原始统计包 · [视觉 #16 / #32 定位说明](msprobe-fault16-32/README.md) · [下载 statistics-original.zip](msprobe-fault16-32/statistics-original.zip)
