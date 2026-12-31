# DemonCATPFI · 0.5.0.dev2026123104

[合一 ZIP](DemonCATPFI-W19-0.5.0.dev2026123104-unified-4bc30d999d9f.zip) · [离线验收与证据范围](unpacked/README.md) · [使用手册](unpacked/MANUAL.md) · [宿主集成](TOOLREPOSITORY.md) · [五份模型清单](unpacked/models/) · [验证清单](unpacked/verification.json)

| 文件 | SHA-256 |
| --- | --- |
| [DemonCATPFI-W19-0.5.0.dev2026123104-unified-4bc30d999d9f.zip](DemonCATPFI-W19-0.5.0.dev2026123104-unified-4bc30d999d9f.zip) | `4bc30d999d9f45ae0bcddca32374a3da1e66e5ec431b0cee9a3a4d7ebe3dd8c2` |
| [demoncatpfi-0.5.0.dev2026123104-py3-none-any.whl](unpacked/demoncatpfi-0.5.0.dev2026123104-py3-none-any.whl) | `80e7e146a0681462611144ef76a6f2629b1fcfbdc06438d3a9d4f00f3b3d96c0` |
| [宿主 cfe.cnf](cfe/cfe.cnf) | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |
| [宿主 pfi_aliases.json](cfe/pfi_aliases.json) | `af197976aea9e64f9fbb72681322bc94e9811fa61426073539d2238a65a4a760` |

本包对应 [产品构建提交](https://github.com/spike677/vllm_ascend_op_fi/commit/cae5795d65ee074644127aa1584cf03f58653882)。主干 [`19af86392c3a2132f10e99e12e98e840ef084f81`](https://github.com/spike677/vllm_ascend_op_fi/commit/19af86392c3a2132f10e99e12e98e840ef084f81) 包含同一实现及配套文档。下载后核对 ZIP 完整摘要，解压至空目录，在解压根目录运行以下命令。

```bash
sha256sum -c SHA256SUMS
python -I -B reconcile.py
```

## 启动与回执

- `permit` 支持单项、子集或全部 46 个精准规范名。允许同时填写两个采样命令。签发范围仍受当前实例适用项、实测采样器和全秩见证约束。
- 默认 `list` 和 `--paired-field` 展示或导出当前实例，`--format sibling` 保持 54 段与 162 个动作。对已知但不适用的命令执行 `show` 可查看 `supported=false` 和具体原因。
- 启用不适用项返回 `SERVICE_ITEM_INAPPLICABLE`，采样器错配返回 `SERVICE_SAMPLER_MISMATCH` 与 `applicable_command`。两类拒绝均为 `RC=4`、`state_unchanged=true`。请保留 `JSON_FILE` 指向的回执。

## 验收范围

本版离线执行 1,074 次测试，去重 1,062 项。两次构建和独立 pip 构建字节一致。已从冻结 ZIP 独立解压、对账、离线安装并验证五份模型清单、宿主导出和卸载。

[命令回放](unpacked/checks/command-replay.json) 记录 40 次双入口操作。Linux 使用真实 CLI、CFE 参数和 Unix 套接字，CPU 控制器使用合成秩数据。未运行宿主 ELF 或真实推理。本版未连接 124。`0.5.0.dev2026123102` 的 124 实卡记录与黄区 87 正式签认作为基线单独保留。物理 A5 待真机签认。

## v6.0 演示与手册

[主干交付导航](https://github.com/spike677/vllm_ascend_op_fi/blob/main/docs/deliverables/README.md) · [浅色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B5%85%E8%89%B2%E7%89%88.pptx) · [深色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B7%B1%E8%89%B2%E7%89%88.pptx) · [逐页讲解](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E9%80%90%E9%A1%B5%E8%AE%B2%E8%A7%A3_v6.0.md)

| 主题 | 审核定稿 | 当前操作与源码 |
| --- | --- | --- |
| 双线架构、Tensor 数据流与 41 条机理逐条说明 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E5%8F%8C%E7%BA%BF%E6%9E%B6%E6%9E%84%E3%80%81Tensor%E6%95%B0%E6%8D%AE%E6%B5%81%E4%B8%8E41%E6%9D%A1%E6%9C%BA%E7%90%86%E9%80%90%E6%9D%A1%E8%AF%B4%E6%98%8E_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/ARCHITECTURE_AND_41_MECHANISMS.md) |
| 开发者上手、源码走读与多注入点手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E5%BC%80%E5%8F%91%E8%80%85%E4%B8%8A%E6%89%8B%E3%80%81%E6%BA%90%E7%A0%81%E8%B5%B0%E8%AF%BB%E4%B8%8E%E5%A4%9A%E6%B3%A8%E5%85%A5%E7%82%B9%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/DEVELOPER_GUIDE.md) |
| 黄区技术说明与 ToolRepository 操作手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/docs/deliverables/DemonCAT_%E9%BB%84%E5%8C%BA%E6%8A%80%E6%9C%AF%E8%AF%B4%E6%98%8E%E4%B8%8EToolRepository%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/19af86392c3a2132f10e99e12e98e840ef084f81/MANUAL.md) |

两套演示、三册 Word、讲稿和速查表按审核版本原样提供。安装命令、版本与边界条件请以本版图文手册为准。

## 独立视觉对照资料

[第 16 行低精度误差累积](fault16/README.md) · [第 32 行输入数据类型强转低精丢失](fault32/README.md)

两个目录的原始采集版本为 [dev3102](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469)。本分支原样继承 [dev3103](https://github.com/spike677/vllm_ascend_op_fi/commit/16821f1d2fa89e990ac15859df78a565eae1083f) 的完整目录对象，包含各自的 B、F 原始数据与校验清单。它们位于合一 ZIP 之外。
