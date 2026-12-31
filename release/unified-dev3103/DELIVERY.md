# DemonCATPFI · 0.5.0.dev2026123103

[合一 ZIP](DemonCATPFI-W19-0.5.0.dev2026123103-unified-f7f881d13761.zip) · [离线验收与证据范围](unpacked/README.md) · [使用手册](unpacked/MANUAL.md) · [宿主集成](TOOLREPOSITORY.md) · [五份模型清单](unpacked/models/) · [验证清单](unpacked/verification.json)

| 文件 | SHA-256 |
| --- | --- |
| [DemonCATPFI-W19-0.5.0.dev2026123103-unified-f7f881d13761.zip](DemonCATPFI-W19-0.5.0.dev2026123103-unified-f7f881d13761.zip) | `f7f881d13761bc5eb7e297e4db5eb695bd2bf11271766bfc7c4ee3e8df8f2178` |
| [demoncatpfi-0.5.0.dev2026123103-py3-none-any.whl](unpacked/demoncatpfi-0.5.0.dev2026123103-py3-none-any.whl) | `3d4e09964b2d31b4302c20ce7211e5b3398a2121abc735db315c3fe689c6032a` |
| [宿主 cfe.cnf](cfe/cfe.cnf) | `53fcc34990488d2698fea2c668877fc38442fd8cf47942e54f09350a113c86ab` |
| [宿主 pfi_aliases.json](cfe/pfi_aliases.json) | `9164716c6b101c059e8d0447d557d361dc55537d2f2860022f5ddd8708e75e4a` |

本包对应 [产品构建提交](https://github.com/spike677/vllm_ascend_op_fi/commit/eb87f888e14761234a8eec041817c0793677b55b)。主干 [`c00b8997e04c0fb419c842a6bbf8e06e11a7bed9`](https://github.com/spike677/vllm_ascend_op_fi/commit/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9) 包含同一实现及配套文档。下载后核对 ZIP 完整摘要，解压至空目录，在解压根目录运行以下命令。

```bash
sha256sum -c SHA256SUMS
python -I -B reconcile.py
```

## 验收范围

本版对 QSA 融合投影按实际 TP 与 KV 头数核对分片和副本。2 个 KV 头在 TP4 下按秩 0、1 和秩 2、3 成对复制。视觉输入强转前对有限峰值按 ±448 饱和。程序包离线执行 1,056 次测试，去重 1,044 项。两次构建及独立 pip 构建字节一致。已从冻结 ZIP 独立解压、对账、离线安装、验证五份清单及 54 段宿主导出并卸载。

`0.5.0.dev2026123102` 的 124 实卡记录与黄区 87 正式签认作为基线保留。新版本未新增实卡测试，未占用 124。离线回放与现场签认分列于 [verification.json](unpacked/verification.json)。物理 A5 待真机签认。

## v6.0 演示与手册

[主干交付导航](https://github.com/spike677/vllm_ascend_op_fi/blob/main/docs/deliverables/README.md) · [浅色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B5%85%E8%89%B2%E7%89%88.pptx) · [深色演示稿，26 页](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E8%B7%A8%E6%A8%A1%E5%9E%8B%E6%95%85%E9%9A%9C%E6%B3%A8%E5%85%A5%E6%96%B9%E6%A1%88_v6.0_%E6%B7%B1%E8%89%B2%E7%89%88.pptx) · [逐页讲解](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E9%80%90%E9%A1%B5%E8%AE%B2%E8%A7%A3_v6.0.md)

| 主题 | 审核定稿 | 当前操作与源码 |
| --- | --- | --- |
| 双线架构、Tensor 数据流与 41 条机理逐条说明 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E5%8F%8C%E7%BA%BF%E6%9E%B6%E6%9E%84%E3%80%81Tensor%E6%95%B0%E6%8D%AE%E6%B5%81%E4%B8%8E41%E6%9D%A1%E6%9C%BA%E7%90%86%E9%80%90%E6%9D%A1%E8%AF%B4%E6%98%8E_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/ARCHITECTURE_AND_41_MECHANISMS.md) |
| 开发者上手、源码走读与多注入点手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E5%BC%80%E5%8F%91%E8%80%85%E4%B8%8A%E6%89%8B%E3%80%81%E6%BA%90%E7%A0%81%E8%B5%B0%E8%AF%BB%E4%B8%8E%E5%A4%9A%E6%B3%A8%E5%85%A5%E7%82%B9%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/DEVELOPER_GUIDE.md) |
| 黄区技术说明与 ToolRepository 操作手册 | [Word](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/docs/deliverables/DemonCAT_%E9%BB%84%E5%8C%BA%E6%8A%80%E6%9C%AF%E8%AF%B4%E6%98%8E%E4%B8%8EToolRepository%E6%93%8D%E4%BD%9C%E6%89%8B%E5%86%8C_v6.0.docx) | [图文版](https://github.com/spike677/vllm_ascend_op_fi/blob/c00b8997e04c0fb419c842a6bbf8e06e11a7bed9/MANUAL.md) |

两套演示、三册 Word、讲稿和速查表按审核版本原样提供。安装命令、版本与边界条件请以本版图文手册为准。

## 独立视觉对照资料

[第 16 行低精度误差累积](fault16/README.md) · [第 32 行输入数据类型强转低精丢失](fault32/README.md)

两个目录沿用 [已采集版本](https://github.com/spike677/vllm_ascend_op_fi/commit/3ead645c8625f0ca01c2c9aeda48dc5cdbd4d469) 的完整目录对象，包含各自的 B、F 原始数据与校验清单。它们位于合一 ZIP 之外。
