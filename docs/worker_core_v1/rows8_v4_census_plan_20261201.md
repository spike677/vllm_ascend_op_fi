# 库行8转V4：真实CP padding普查计划（本轮不执行）

负责人2026-12-01决定：Qwen3.8不做代理，库行8转DeepSeek V4线。
本文件只是计划，不开卡、不启动实例、不新增注入代码、不授予资格。
库行8指context parallel的padding错误，和公共8.restore_offset的MoE反排列不同。

## 先确认部署与卡数

DeepSeek V4为MLA，符合已观察到的V2 PCP“MLA模型”前提；仍须核对V4现场
实际vLLM/vllm-ascend版本、patch、V2 runner是否启用、TP/EP/CP支持和内存需求。
不把蓝区0.26的PCP代码当作黄区0.30或其他现场版本已经可用的证明。
CANN按V4的实际批准路线核对，不混用Qwen的9.1 Native库。

先保存启动命令、环境变量、config/量化/index SHA、镜像ID/digest、版本和以下源码
SHA：platform并行校验、ParallelConfig分组、实际runner、pcp_manager、MLA/稀疏
attention backend、slot mapping及padding/unpadding函数。确认PCP参数真实存在：

```bash
python -m vllm.entrypoints.openai.api_server --help > v4-cp-help.txt
python - <<'PY'
import inspect
from vllm.config import ParallelConfig
print(inspect.getfile(ParallelConfig))
print(inspect.signature(ParallelConfig))
PY
```

读取实际版本的world_size与group构造式再排卡。若该版本采用TP×PCP、DCP复用组的
拓扑，候选如下（仅排期估算，不能直接执行或承诺可装下模型）：

|目的|候选配置|所需设备|前提|
|---|---|---:|---|
|保持现役TP8做PCP|TP8、PCP2、DCP1|16|真实V2 runner及MLA PCP支持，TP×PCP分组得到验证|
|8卡PCP候选|TP4、PCP2、DCP1|8|TP4权重/量化分片和显存另行批准，不能偷偷降TP|
|保持TP8做decode CP|TP8、PCP1、DCP2或8|8|真实后端允许对应DCP，模型cache分片/归约正确|

在CLI帮助及配置校验确认后使用对应参数名：--tensor-parallel-size、
--prefill-context-parallel-size、--decode-context-parallel-size。
V2 runner开关以现场版本为准（若使用VLLM_USE_V2_MODEL_RUNNER则先确认代码读取它）。
现役EP不因本任务静默改变；分别记录TP、PCP、DCP、EP组的rank和物理设备。
只有8卡且不能改变TP8时，不安排需要16卡的PCP2，先审DCP或等待负责人窗口。

## 只读普查顺序

1. 不加载权重执行配置校验；任何框架拒绝原样记录，不能去掉assert。只读确认
   runtime选中的backend，而非根据类名“MLA”推断支持。
2. 新专用实例，禁用prefix cache/speculation，固定seed，有限且稳定基线。先CP1
   对照，再批准的CP>1实例；不要改正在验收的Qwen r4服务。
3. 根据实际padding对齐量选择L=a−1、a、a+1三组短请求及现场允许的长请求。
   a来自真实group/tile逻辑，不固定猜128。分别记录prefill与decode的实际执行。
4. 每步每层记录：原请求ID、有效长度、全局token位置、各CP rank本地行、padding
   行、gather/scatter或restore索引、seq_lens、slot_mapping、page/block归属、mask
   和有效范围，以及TP/CP组身份。预算不足明确截断并判证据不完整，不补默认值。

## padding从哪里来、在哪里屏蔽

从实际runner的CP输入准备进入pcp_manager/长序列元数据，寻找根据CP组大小
补齐token数、分配本地token/positions/slot mapping的真实代码；再沿其返回张量
进入实际MLA后端。候选目录为worker/v2、context_parallel和实际pcp_manager，
具体函数由源码及调用观测确定，不能仅凭目录中的实现就登记实际命中。

分别证明：输入token/positions补齐；有效长度或mask排除padding；KV写入排除无效
槽位；各rank attention结果在归约/拼接后裁剪回合法行。DCP可能只对cache长度或
归约分块补齐，并不一定生成token padding；没有真实padding就判当前路径不适用。
Sparse MLA还需核对有效稀疏key集合，不能把top-k无效索引与CP padding混为一谈。

## 真实消费者与计划注入点

消费者链须实测闭合：CP准备的本地行/positions/有效范围 → 实际MLA/稀疏attention
算子读入 → CP结果归约或还原 → 下游投影/残差真实读取 → 同请求logits。
逐调用关联同一步、同一层、请求ID及CP组；EP的MoE combine不是本任务消费者。

计划候选（普查后只选真实存在的一种，不同时开发）：

- padding位置错位：在真正的CP padding/restore索引边界，把已存在的padding行
  错映到本请求有效行，保持张量/页面边界和请求隔离。
- padding未屏蔽：在实际长度或mask消费者边界，错误纳入本请求已有padding位置。
  不能扩大到未分配cache、越界稀疏索引或其他请求页面。

只有证明padding被算子读取并影响真实下游才能进入注入验收。全rank持续触发只
覆盖实际调用；条件命中点不插入全组通信。索引/瞬时输入按既有租约同stream恢复；
涉及持久cache则须先证明页面代际和恢复边界，否则拒绝。禁止造一个新padding
张量再声称捕获了原机制。

后续验收要求：同Worker两个owner、逐rank八项计数及changed_elements、消费者、
OFF/health及金丝雀、资源清零；无padding、CP1、缺rank/组身份、错误mask范围、
缺许可和跨请求映射负例。故障效果用logits差异，不要求token改变。
本轮只交此计划；部署选择、源码审查和卡位获批后才开始普查。
