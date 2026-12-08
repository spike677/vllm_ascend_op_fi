# 第7行 MLP贡献丢失：Qwen3.8 推理 msprobe B/F 数据

已实现并实测：`mlp.contribution_loss`（内部 `b3.row7.mlp_contribution_loss`）把64层 MLP 输出贡献置零。本次同题基线输出正常片段，故障输出连续句点，关闭后恢复。

| 组 | 推理原文（8 token） | 网页原件 | 下载 |
| --- | --- | --- | --- |
| baseline（B） | `The sky appears blue because sunlight scatters` | [B目录](baseline/observation/) | [baseline.zip](downloads/baseline.zip) |
| fault（F） | `........` | [F目录](fault/observation/) | [fault.zip](downloads/fault.zip) |
| restored（恢复证明） | 与基线相同 | [恢复结果及完整logits哈希](inference_result.json) | 随B包公共材料 |

## 与上一次格式一致的部分

参考[故障33数据分支](https://github.com/spike677/vllm_ascend_op_fi/tree/12f4c806af35f32279881bb4e08457b9c786fb23)：独立数据分支、`baseline/`与`fault/`网页分组、`downloads/baseline.zip`与`downloads/fault.zip`、原始三件套、来源映射、manifest与SHA256。最近的[三案例最小交付](https://github.com/spike677/vllm_ascend_op_fi/tree/e89390367b54a17ba6474de06f6b0833c44ee3a3/experiments/qwen38_demo_cases_20261201/selected)同样保留B/F和原始step编号，恢复另附证明。

两包解压到同一目录，路径不冲突：

```text
data/cases/baseline/observation/step8…step15/rank0…rank1/{dump,stack,construct}.json
data/cases/fault/observation/step16…step23/rank0…rank1/{dump,stack,construct}.json
data/cases/{baseline,fault}/config_rank{0,1}.json
data/cases/{baseline,fault}/inference.json
data/common/    # B包附带推理/恢复证明、配置身份、来源映射、采集工具
```

step8/16分别为B/F的prefill，之后7步为各自生成路径的decode。原step、rank编号及JSON内容保持原字节。双方各16个rank-step，共32个窗口、96个原始统计/栈/结构文件。网页原件与ZIP同名文件逐字节一致。

## 采集与检查

- 2026-12-08，A2卡2/5，Qwen3.8-27B-W8A8，TP2、vLLM 0.26、eager；使用已安装full-c23-r2的B3 Control/Worker，离线LLM.generate。未修改产品代码或登记资格。
- msprobe `statistics/mix`全模型64层，每组prefill+7 decode；记录Max/Min/Mean/Norm、调用栈、模块结构，不含完整张量。统计归约使用CPU副本，私有NZ格式保持原观测器跳过策略。
- temperature=0、seed=42、max_tokens=8、logprobs=5、ignore_eos=True。提示词见 [inference_result.json](inference_result.json)。8 token为定长片段，不代表完整长回答。
- 基线和故障各自“采集/不采集”的完整logits逐位一致；故障文字均为`........`。
- 首次故障请求每rank 64目标×8步，512次应用、512次真实消费、0失败；故障采集重复一次后累计各1024次。
- clean成功，恢复8步完整logits与稳定基线逐位一致，owner清空、活动资源审计归零。两个Worker及隔离监控已退出。
- [prefill模块统计对照](prefill-statistics-comparison.json)：第0层decoder输出第一路Norm为21→0→21，残差一路不变。这是按模块记录顺序的变化定位，不是独立的首个API因果归因。MSProbe的MLP后置hook注册更早，可能看到注入前的MLP返回；下游decoder返回反映置零结果。
- 第7行是MLP贡献丢失的现象复现，不模拟MoE路由容量机制。统计相等不等于完整张量逐位相等；恢复逐位证明使用记录的完整logits哈希。

预热step0–7和恢复step24–31的统计原件保留在本地/124完整包，本分支只发布B/F统计，恢复证明随包。源完整包SHA：`a50f78ebffa56c2add15b6612deb18c557ac1884af8f3b460a00463af4496183`。

## 校验

```bash
python verify_downloads.py
python verify_downloads.py --extract-to /path/to/new-directory
sha256sum -c SHA256SUMS
```

验证ZIP SHA、内部逐文件清单、B/F原字节映射、网页/ZIP一致性及恢复/观测透明性的哈希对照；解压目录必须不存在。

[机器清单](manifest.json) · [原件映射](source_mapping.json) · [校验回执](verification.json) · [SHA256SUMS](SHA256SUMS)
