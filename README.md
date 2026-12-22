# Qwen4 第 31-B 条 · 单服务 TP2 的 msProbe 统计

2026-12-22，A2 双卡。窗口 `qprod225a` 已完成并释放。两秩均核实了 10 层主投影错用原始前驱尺度、索引保留当前尺度、清理后两条读边恢复。三次回答均为 **3, 6, 8**。本题没有观察到文字变化。

**验收范围**　31-B 的共享 QSA 主投影尺度错配、连续解码、实际数值变化和清理通过。420 个存在有效前驱的位置有 414 个改值、6 个等值。尺度相对变化绝对值中位数为 15.70%。单题无法估算模型准确率降幅。参见[变化幅度和输出分析](impact-225a.md)。

## 先看哪份数据

|阶段|原生步骤|推理与统计|下载|
|---|---|---|---|
|正常|0–7|[回答](baseline/inference.json) · [统计](baseline/observation/)|[baseline.zip](downloads/baseline.zip)|
|注入|8–15|[回答](fault/inference.json) · [统计](fault/observation/)|[fault.zip](downloads/fault.zip)|
|清理后|16–23|[回答](restored/inference.json) · [统计](restored/observation/)|[restored.zip](downloads/restored.zip)|

三包可合并解压。第一包的 `data/common/` 含[命令及分秩结果](inference_result.json)、[原请求](request.json)、[独立统计对照](statistics_review.json)、[交叉复核](crosscheck.json)、[逐层变化](impact-225a.md)与[测量结果](measurement-225a.json)。所有原生统计按原始字节、step 和 rank 保留。配置中的 /evidence 路径指向试验容器。以 [source_mapping.json](source_mapping.json) 对应本地文件。

本次使用原生 vLLM 单 API、一个 EngineCore、DP=1、TP=2。保留 eager、前缀缓存与异步调度。输入为 `Sort 6, 3, 8 in increasing order.`，temperature=0，seed=42，ignore_eos=true，三次均达到 8 个输出词元的长度上限。各有 36 个 prefill 位置及 7 个单行 decode，生成了 8 个 token。两个 rank 处理同一批 43 个有效位置。

## 复核一个跨步样本

在 rank 0 的第 3 层，比较 [step9](fault/observation/step9/rank0/dump.json) 和 [step10](fault/observation/step10/rank0/dump.json)。在两个文件中，`NPU.npu_dynamic_quant.0.forward.output[1]` 表示本次原尺度，`NPU.npu_quant_matmul.0.forward` 与 `.1.forward` 的 `input_kwargs.pertoken_scale` 分别为主投影和索引实参。用同目录的 construct.json 和 stack.json 核对所属层与调用点。

|绝对位置|本次 DQ|主投影实收|索引实收|
|---|---:|---:|---:|
|36|0.0185777564|0.0269438978|0.0185777564|
|37|0.0209153537|0.0185777564|0.0209153537|

位置 37 的主投影实收等于位置 36 的**原始**尺度，没有沿用位置 36 已错配的值。单个 decode 的尺度形状为 [1]，可从统计值复核相邻 decode。每秩 60 个此类位置中 57 个不同、3 个等值。首个 decode 的供体是 prefill 末行，多行的极值不能定位该行。这个边界和 prefill 内的逐位置归属使用本机独立保留的实际操作数核对。

## 读者和恢复

依次执行 `dcat show quant.previous_token_scale`、正常请求、`dcat inject quant.previous_token_scale`、具名 query、故障请求、具名 query、`dcat clean quant.previous_token_scale`、`dcat query`、恢复请求。所有命令退出码为 0。注入只改变共享动态量化包的主 QMM 私有 pertoken_scale。原编码与权重保持，索引读同一生产者本次原值。第 31-A 条、固定倍率、双读者均错配、专家路径和其他部署均不在本次结论内。

|每秩结果|正常|注入|恢复|
|---|---:|---:|---:|
|主投影有效层位置|430|430|430|
|主投影尺度改变|0|414|0|
|索引尺度改变|0|0|0|
|主投影和索引调用|160|160|160|

注入时每秩 10 个位置无供体、0 个无效、6 个等值、414 个改变。70 个跨步供体位置中 67 个改变。两秩 Q 头分别为 [0,8) 和 [8,16)，各持有一个 KV 头，主投影本地宽 4608，索引复制宽 640。全部 10 层均有主投影改值，逐层见 [分层核对](layers.csv)。同请求同位置的张量并行分片不重复统计。

清理按本代标识核对了暂停、前缀和编码器缓存处置、两秩原始字段读回、历史释放、零绑定、零钩子、零租约、调度恢复和后续请求。三次返回的 token ID 一致。首 token 的 logprob 约为 −0.390、−0.603、−0.511。基线与注入在第一个目标 DQ 的输入上就已有数值差异。故障归属由各阶段内部生产与实收的配对证明，不能从跨阶段差异倒推唯一原因，也未证明完整 logits 或各层输出逐位恢复。

## 统计边界

- msProbe `task=statistics`、`level=mix`、`summary_mode=statistics`、`async_dump=false`、空 tensor_list。每一步分秩保留 dump、stack、construct，共 48 个 rank-step，144 份原件。两秩合计 480 次 DQ、960 次 QMM 的尺度极值、结构和栈齐全。全部 960 次 QMM 的实际层、形状、类型、尺度及输出极值与独立留样核对一致。
- 采集日志有 96 次 Triton 输出统计失败。该镜像的 aclnnMax 不支持 DT_UINT64。相关数据留缺，不作零或一致处理。未给出全图无缺口的首差定位。统计模式没有保存权重或完整张量。私有激活副本与统计分开，不在本包。
- 本次使用原采集器的统计归约并保留推理模型原 forward 身份。历史第 7 行曾在 CPU 副本上归约。本次没有另做开关采集的完整 logits 透明性对照。只对本次 Qwen4 单服务实测负责。

## 获取与校验

可下载三个 ZIP 并解压到同一目录。阶段包保留原始统计和推理返回。正常组同时包含公共核对结果。分支根目录提供 `verify_downloads.py` 和 `SHA256SUMS`。如需把 ZIP 与原件逐一比对，请下载完整分支并在根目录执行以下命令。

```sh
python verify_downloads.py
sha256sum -c SHA256SUMS
```

第一条命令检查三包、映射、阶段与清理记录，第二条命令用于支持 sha256sum 的环境。校验器的 inference_qualification 字段不授予通用服务资格。本次仅验收该部署下的 31-B 机理和数值变化。

公开包保留全部 144 份原生统计、6 份统计配置及三次推理结果。正常组的公共材料经过筛选，省略内部运行标识、服务器路径脚本和控制细节。原始张量、权重及服务日志均未随包分发。
