# DemonCATPFI · 0.5.0.dev2026123105

[合一 ZIP](DemonCATPFI-W19-0.5.0.dev2026123105-unified-87a1689b223f.zip) · [离线验收与证据范围](unpacked/README.md) · [使用手册](unpacked/MANUAL.md) · [宿主集成](TOOLREPOSITORY.md) · [五份模型清单](unpacked/models/) · [验证清单](unpacked/verification.json)

| 文件 | SHA-256 |
| --- | --- |
| [DemonCATPFI-W19-0.5.0.dev2026123105-unified-87a1689b223f.zip](DemonCATPFI-W19-0.5.0.dev2026123105-unified-87a1689b223f.zip) | `87a1689b223f06e27848fb0029cac05b176e78dd7949a0d407febb38d2b2cffe` |
| [demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl](unpacked/demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl) | `4fe21704d6ead756e60626dc82f4b175e363747f3e47a8d02db3ed5b30a2a5a8` |
| [宿主 cfe.cnf](cfe/cfe.cnf) | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |
| [宿主 pfi_aliases.json](cfe/pfi_aliases.json) | `32eeeced608186909d7a6123f2da4319d4bfc566091f3937bed53616124add60` |

本包对应 [产品构建提交](https://github.com/spike677/vllm_ascend_op_fi/commit/d68098b62d3c8d753e997747872a54d47707bd90)。主干 [`41106cc083f09f5582beb30d13e179cbdae09469`](https://github.com/spike677/vllm_ascend_op_fi/commit/41106cc083f09f5582beb30d13e179cbdae09469) 包含同一实现及配套文档。下载后核对 ZIP 完整摘要，解压至空目录，在解压根目录运行以下命令。

```bash
sha256sum -c SHA256SUMS
python -I -B reconcile.py
```

## V4.1 与本地控制

- 第 26 行有效前缀写入保留残差尾行，第 38 行分开统计 INT8 往返的有效行和填充行变化，第 39 行仅在有效行执行全 K 抵消。详见[合成秩记录](unpacked/checks/padded-domains.json)。
- 原生中间件可与业务中间件并存。省略 `model_sha256` 时固定实际清单摘要。启动按属主收紧目录权限，核对租约和监听后清理失效套接字。活跃主控继续独占。
- 只读传输失败或变更发送完成前失败，回执为 `RC=4` 与 `state_unchanged=true`。变更发送完毕后未取得有效回包时为 `RC=5` 与 `status_unknown=true`，先查状态。请保存 `JSON_FILE`。
- `permit` 可填精准规范名子集或全部 46 项。静态导出 54 段、162 个动作。签发仍须满足实例适用性、采样器与全秩见证。

## 验收范围

| 核验 | 结果 |
| --- | --- |
| 离线测试与封包 | 1,121 次，去重 1,109 项。两次 wheel 构建与独立 pip 构建一致。两次 ZIP 一致，已独立解压、对账、离线安装和卸载。 |
| DP2×TP4 行填充 | CPU 串行模拟 8 个秩及对端，64 个有效行与物理行组合。每个算子 512 次命中和消费，卸钩后原始字节差异为零。 |
| [Linux 本地控制](unpacked/checks/linux-edges.json) | 12 项检查通过。未配置服务时两个入口的 7 个旧名共 14 份只读回执均为 RC=4。 |
| [双入口回放](unpacked/checks/command-replay.json) 与 [五清单矩阵](unpacked/checks/command-matrix.json) | 40 次 Linux 套接字操作、4,000 条进程内命令回执。CPU 控制器采用合成输入，未运行宿主 ELF。 |

黄区 87 对直接基线反馈 51/54。请在原生双前端、非融合 DP2×TP4 环境复验第 26、38、39 行和阶段 0 的旧命令查询。本版未连接 124，未新增 NPU 推理结果。`0.5.0.dev2026123102` 的 124 实卡记录与黄区 87 正式签认另列于验证清单。物理 A5 待真机签认。

## v6.0 演示与手册

[主干交付导航](https://github.com/spike677/vllm_ascend_op_fi/blob/main/docs/deliverables/README.md) · [浅色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B5%85%E8%89%B2%E7%89%88.pptx) · [深色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B7%B1%E8%89%B2%E7%89%88.pptx) · [逐页讲解](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E9%80%90%E9%A1%B5%E8%AE%B2%E8%A7%A3_v6.0.md)

| 主题 | 审核定稿 | 当前操作与源码 |
| --- | --- | --- |
| 双线架构、Tensor 数据流与 41 条机理逐条说明 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E5%8F%8C%E7%BA%BF%E6%9E%B6%E6%9E%84%E3%80%81Tensor%E6%95%B0%E6%8D%AE%E6%B5%81%E4%B8%8E41%E6%9D%A1%E6%9C%BA%E7%90%86%E9%80%90%E6%9D%A1%E8%AF%B4%E6%98%8E_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/ARCHITECTURE_AND_41_MECHANISMS.md) |
| 开发者上手、源码走读与多注入点手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E5%BC%80%E5%8F%91%E8%80%85%E4%B8%8A%E6%89%8B%E3%80%81%E6%BA%90%E7%A0%81%E8%B5%B0%E8%AF%BB%E4%B8%8E%E5%A4%9A%E6%B3%A8%E5%85%A5%E7%82%B9%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/DEVELOPER_GUIDE.md) |
| 黄区技术说明与 ToolRepository 操作手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/docs/deliverables/DemonCAT_%E9%BB%84%E5%8C%BA%E6%8A%80%E6%9C%AF%E8%AF%B4%E6%98%8E%E4%B8%8EToolRepository%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/41106cc083f09f5582beb30d13e179cbdae09469/MANUAL.md) |

两套演示、三册 Word、讲稿和速查表按审核版本原样提供。安装命令、版本与边界条件请以本版图文手册为准。

## 独立视觉对照资料

[第 16 行低精度误差累积](fault16/README.md) · [第 32 行输入数据类型强转低精丢失](fault32/README.md)

两个目录的原始采集版本为 [dev3102](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469)。本分支原样继承 [dev3104](https://github.com/spike677/vllm_ascend_op_fi/commit/a95ae15dc75c27660f2d5f807bb472696ec95374) 的完整目录对象，包含各自的 B、F 原始数据与校验清单。它们位于合一 ZIP 之外。
