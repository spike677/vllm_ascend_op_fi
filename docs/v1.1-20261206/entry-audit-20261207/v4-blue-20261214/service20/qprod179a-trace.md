# qprod179a 三处清理后输出变化的原件对齐

2026-12-21 复核 [原窗口结论](paired-dev179.md) 和 [逐项记录](qprod179a-trace.json)。只重放蓝区 Qwen4 DP2×TP1/EP2 的三个归档，没有发送推理、控制请求或改动制品。保留四次状态恢复及审计结果，三次精确输出差异仍未定因。本次没有新增四卡、ELF 或交付资格。

## 哪些分数在改选之前就不同

24 对基线和清理后请求中，3 对在同一题 What comes after Monday? 上改选。均为第三波的第二题，输入索引 4，choice 0，提示长 28，缓存命中数 0。两边先选出 38867、0。第 3 个输出的绝对位置是 30，基线选择 10838，清理后选择 25677。基线该位置选中值的 logprob 为 −0.4644088745，与第二名相差 1.5。前两名在原件中的显示字符串及字节均为空，无法据此给未选中的项命名，也不据此认定两列严格反序。位置 31 的自由生成已分叉。

| 项目 | 周期，从 0 起 | 同一选中 ID 首次分数不同 | 第 3 个输出清理后 logprob | 与第二名之差 | 同周期无授权对照中整波重现 |
|---|---:|---|---:|---:|---|
| 26 dcat | 0 | 第 1 个，−0.661734 → −0.597240 | −1.197023 | 0.250 | 0/3 |
| 26 蓝区 registry | 1 | 第 2 个，−0.928282 → −0.856081 | −0.904043 | 0.625 | 0/3 |
| 28 蓝区 registry | 3 | 第 1 个，−0.661734 → −0.597240 | −1.197023 | 0.250 | 1/3 |

“整波重现”要求同一提交顺序、每题规范请求 SHA、实际提示 ID、缓存长度、全部输出 ID 和完整 API logprobs 对象一致，含 3 题共 12 个选中值和各自的 top5、显示项与字节。独立保存请求 ID 和原件摘要。不同调用的 ID 和时钟不参与分数比较。

- qprod179n 安装但未授权、零注入。跨周期查找时，`plain-2-0-2`、`plain-3-2-2` 两波均完整重现 26 dcat 与 28 registry 的清理后记录。只有后者与 28 registry 同周期同一轮。26 registry 的序列也曾出现，其分数无完整匹配。12 次同题中 1 次前缀提前分叉，余下 11 次选中基线 ID 9 次、替代 ID 2 次。
- qprod179u 无扩展。12 次同题中 3 次前缀提前分叉，余下 9 次均为基线 ID。三个差异周期内可比 7/9。短样本未观察到替代值，不能排除调度或算子差异。
- 整波相同只证明这些 API 输出可在无注入时出现。跨周期匹配独立留作参照，不计作同周期，不将三个差异重复累加为多份独立对照，不替换任何正式入口的恢复回执。

## 逐请求、有效行与实际掩码

激活期累计 query 逐波取增量，24 份内部请求摘要含 96 段、828 个有效行。每段关联 rank、boot、引擎、状态槽、逻辑起点、行偏移、有效及物理行数、读取路径。这里的步号为本秩本代已记录的业务步序，不含空跑。各步物理行数均等于有效行数。安装实现 `service_q4_row_extent.row_extent` 在运行时检查 is_padding，原件保留通过后的行数，没有保留完整采样掩码。

24 份激活期响应按本波已缓存长度及独占末位置各有一个长度候选。第三波索引 4 在四周期分别对应引擎候选 0、1、1、1，槽均为 7。请求摘要来自 `service_local_roles._Scheduled.prepare` 的内部 sequence。参考源码 `vllm/v1/engine/input_processor.py:375–392` 默认给内部 ID 加随机后缀。三窗缺少外部与内部 ID 的实际连接记录，不能把唯一长度当作身份。激活期的归属、排程或行掩码不转用于基线、清理后和两套无注入对照。已提交三题不保证实际同批。

## 下一个相容独立测量所需的最小增量

先保留同一题组、请求顺序、提示、缓存和采样参数。现有 API 值足以比较选中分数，缺口集中在基线和清理后两侧的实收数据。避免重复只有 HTTP 回包的窗口。

1. 保存实际分配的外部请求 ID、内部 ID 摘要与槽代际的连接记录，绑定独立核实的服务代、Worker 启动号、引擎、TP 成员序、rank 和容量。保留随机化，拒绝重用旧槽记录。独立归档并核原件 SHA。
2. 核实实际 Runner 分派。参考 `vllm_ascend/worker/v2/model_runner.py:1242–1272,1336–1383`、`vllm/v1/worker/gpu/model_runner.py:1739–1819`。取各侧逐步真实请求序、槽映射、query_start_loc、输入 ID、位置、有效数、物理数、is_padding、logits_indices、num_sampled、num_rejected 和实际选中 ID。第 3 个输出要核位置 29 的输入行到输出位置 30，不直接用输出序号索引前向张量。保留目标行实际生效的词表、结构化约束和采样掩码原件与摘要。无草稿也要区分未完成预填与实际采纳行。
3. 取同一采样口径下 10838 与 25677 两列的真实分数，核首个可见差异以及决策位置。参考 `vllm/entrypoints/common/cli_args.py:119` 有 `--return-tokens-as-token-ids`，须另验实际返回格式及两 ID 均在候选中。仅有前端显示值或一列缺失时不推算。参考源码未证明运行时分派。
4. `tools.service_validation.paired_trace_rows.paired_samples(before, restored, pre, off)` 用于上述独立采集后的逐对核查。pre、off 各含外部已核的 grant、bridge、batch，字段示例见 `tests/product_tools/test_paired_trace.py::WorkerSample`。校验限定线性文本、单 choice、贪心、无草稿和无 batch_sharder。按实际 sampler 行序传入，掩码摘要需由原件审查独立确认。当前行布局一致不代表整个调度过程一致。真实采集与接口仍待相容窗口，CPU 夹具不回填历史。

## 离线复算

使用已单独安装、无源码覆盖的 `demoncatpfi-0.5.0.dev2026122009`，wheel SHA256 为 `6ea97385b97cdb15626552ddc217aa6b712c868e780c2cdbf81ebc416a8ebeb1`。从仓库外使用该环境的 Python，工具路径追加到已安装模块之后。命令中的 ROOT 为蓝区内层工作树绝对路径。输出到新文件核对，不覆盖原件。

```powershell
$base = Join-Path $ROOT '.codex-tmp'
python -I -B -c "import sys; sys.path.append(sys.argv.pop(1)); from tools.service_validation.paired_trace import main; main()" $ROOT `
  --active "$base/dcat-blue-1215-service-qprod179a/evidence.tar.gz" d6e061590447a33bce4dc026e89d35b412c39e2984964d1cfc71e73026406af1 `
  --unarmed "$base/dcat-blue-1215-service-qprod179n/evidence.tar.gz" 301973ad3eac324261df68e05b5c0f46162e894be9fe7a0adde117f582b907cb `
  --native "$base/dcat-blue-1215-service-qprod179u/evidence.tar.gz" 0e9532e4b4ba1311eea2bd38c498a35cc13dcde50810b70d92463299d76d8e82 `
  --out ./paired-trace-replay.json
Get-FileHash ./paired-trace-replay.json
```

复用 `paired_text_archive.Window` 和 `paired_native_control.compare` 重验三窗身份、指令、回执与释放。对应 JSON SHA256 为 `5f5d4b0eee499ba4b3909d14a05bb3a2abb4dfadee8ee7d7a61597ce5107d98c`。新增 9 项及原有 native、text controls 共 16 项测试通过，覆盖早分叉、空显示、缺分、错代、同槽重用、采样行错位、掩码异常和并列分数。
