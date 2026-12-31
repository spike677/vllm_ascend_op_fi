# DemonCATPFI W19 · 0.5.0.dev2026123102

[操作手册](MANUAL.md) · [开发指南](DEVELOPER_GUIDE.md) · [41 项分类](PRECISION_41_TAXONOMY.md) · [宿主部署](TOOLREPOSITORY.md) · [A5](A5.md) · [测量报告](msprobe/MSPROBE_16_32_REPORT.md)

W19 扩展 image_patches，支持 Linear、批大小为 1 的三维线性输入、Conv2d 和 Conv3d。非对称填充按几何计算。`vision.operand_quant` 对输入、权重和可选偏置分别按张量作对称伪量化，支持 2、4、8 位，默认 4 位。`vision.input_quant` 只改输入。持久参数不写回。

原有 52 个短名完全保留，新增 `pfi_sampling_exp_noise`、`pfi_vision_operand_quant`。宿主共 54 个 section、162 个动作。7 个历史拼写只在解析时兼容。35 个在线行号共 45 个精准操作，第 24 行依实例择一。另有 8 个通用现象。

## 离线核验与现场复查

1. 下载 ZIP 后先对照交付页的完整 SHA-256。解压到空目录，执行 `sha256sum -c SHA256SUMS` 与 `python3 -I -B reconcile.py`。离线核验器只使用标准库，含完整文件集合、wheel RECORD、清单摘要、动作、回执和测量断言。
2. 在对应 vLLM 镜像按 [MANUAL.md](MANUAL.md) 安装 wheel 并绑定受审清单。区分 [宿主静态 CFE](TOOLREPOSITORY.md) 和按实例导出的 `--paired-field`。静态文件始终同时列出两种采样机理，每个实例只导出实际实现。
3. 新权重可用 `python3 tools/model_manifest draft --help` 查阅草稿参数。只有 vision_config 与可识别视觉补丁权重共同成立时才提出适配候选。人工审查真实首读者后再用 check 和摘要绑定。五份既有清单与示例不因新增几何自动取得实机签认。
4. 用相同真实图片、固定 seed 分别执行基线、注入后请求和清理后请求。查询核对各秩命中、首读者及失败数。清理检查缓存重置、参数恢复和钩子归零。操作数与输出的核验见 [首差报告](msprobe/MSPROBE_16_32_REPORT.md)。原始张量保留在督导 outputs，随包携带测量结果、原始包哈希与复算脚本。
5. [启动记录](launch/) 含实测窗口的完整 argv 与环境。配置路径属于采集容器，现场请按手册选择模型路径和监听配置。启动时保留前缀缓存、异步调度和专用扩展，勿将无卡模拟当作黄区签认。

## 本轮证据范围

| 窗口 | 实例 | API 前端 | 聊天 200 | 精准闭环 | 秩命中合计 | 最大合批 |
|---|---|---|---:|---:|---:|---:|
| `bf06` | Muse-1.5-BF16-8-layer | default | 33 | 4 | 42 | 4 |
| `q1906` | Qwen4-full-W4A8 | 1 | 41 | 5 | 32 | 4 |
| `q206` | Qwen4-full-W4A8 | 2 | 46 | 5 | 42 | 4 |

- 三次完整服务验收合计 14 个精准闭环和 120 次聊天成功。真实全权重 Qwen4 W4A8 执行五项，Muse BF16 八层样板执行四项。单实例先精准、再 effect.repeat、再精准，均有容器 dcat 与宿主 CFE 命令。宿主用同级目录参数记录器和容器 registry 核对，未签认现场 dcat ELF。
- 连同探针窗口，共 7 个已验收的 124 服务窗口，134 次聊天 HTTP 200、20 个精准闭环，两秩累计命中 128 次。失败、拒绝与停注后钩子均为 0。18 个可在同一窗口比对响应摘要的闭环有 18 个恢复一致。冷启动故障另与独立 B 对比。文本相同不代表没有命中。
- 通用 Conv2d 在 CPU 上使用真实 PyTorch 与 msProbe L0、L1、mix 验证。NPU 实测为 Qwen4 的 5D 和 Muse 的 2D。DeepSeek V4.1 本轮限无卡预检。三大家族之外未引入模型。
- 6 套 A2/A3 镜像无卡预检、40 例融合模拟及 296 例 A5 镜像模拟。历史摘要导致的首轮 A5 验收脚本失败单列在 [首轮记录](checks/first-attempts.json)。其他未纳入的窗口见 [诊断](checks/diagnostics.json)。
- 离库 CPU 共 1,036 次，去重 1,024 项，零失败、零跳过。38 个缺件反例均拒收。W10、W11 及 W13 至 W18 通过离线升降级和卸载。双构建与独立克隆 pip wheel 使用发布脚本固定的 SOURCE_DATE_EPOCH=1704067200，产物逐字节一致。

[窗口矩阵](matrix.csv) · [逐项闭环](cycles.csv) · [宿主动作](host-actions.csv) · [清场](final-cleanup.json) · [构建及验证](verification.json) · [主干源码](https://github.com/spike677/vllm_ascend_op_fi/commit/546404197ac1e727587814779bc43841ee643d3a)

## 黄区 87 待签认

- DeepSeek V4.1-Flash 全权重 DP2×TP4、EP8 关闭融合，分别对 `moe.expert_overflow` 和 `moe.router_round` 核对 AlltoAllV、MC2 的非自逆映射、消费和停注。124 历史服务走 AllGather。
- Muse 1.5 BF16 52 层 TP4 每秩 8Q 对 1KV。`attention.paged_blocksize_tiling` 先跑 3500 token 短对照，换前缀再跑 4800 token 并解码 4 步，核对所有全局层明细与恢复回执。
- A5 仍需实机。保留完整启动、各秩命中和清场记录。

| 文件 | SHA-256 |
|---|---|
| wheel | `258361e09c6894678f6c1f1726919693a64aead305f6675d3fbc972d87ffc8b7` |
| cfe.cnf | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |
