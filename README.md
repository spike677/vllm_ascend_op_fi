# DemonCAT 通用现象 · 复杂汉字注入

**交付候选 dev236**　[下载复验包](./Effects-Han-dev236-TP2-20261224-05c0d8ee9fb4.zip) · [Muse DFlash 黄区任务](./Muse-DFlash.md) · [校验文件](./SHA256SUMS)

本包沿用 `dcat "inject effect.rare_char"`。在主模型逐步生成时，工具只在 logits 副本上提高候选的分数。原生采样器保留选词和停止权。MTP 和 DFlash 的草稿模型、助手分数与最终回答不受工具直接改写。

## Qwen4 MTP 实测

124 上的 Qwen4 W4A8 使用 MRv2、DP1 × TP2、eager 和一步 MTP。dcat 与注册表在同一实例合计完成 8 个启停周期、264 份回答和 56 份双秩控制核对。计数按请求统计，两个 TP 副本只计一次。

| 目标 | 目标字符数（基线 / 开启 / 停注后） | 开启时正文出现目标字符 | 贪心 | 随机 |
|---|---|---|---|---|
| 复杂汉字 | 0 / 381 / 1 | 22/22 | 10/10 | 12/12 |
| 日文假名 | 0 / 59 / 0 | 18/22 | 9/10 | 9/12 |
| 韩文音节 | 0 / 165 / 0 | 20/22 | 9/10 | 11/12 |
| 西里尔字母 | 0 / 197 / 0 | 16/22 | 5/10 | 11/12 |

本实例筛到 59 个单 Token 和 2624 个双 Token 候选字。开启后，原始 Token 与正文同时匹配的单 Token 字有 183 次、双 Token 字有 198 次，共 137 种字形。两类在 22 份开启回答中均出现。22 份都达到长度上限，5 份含替换符，有 1 次末尾为可能的首段，未计作整字。个别回答连续重复同一个汉字。原始序列无法单独证明末尾首段由增强引起。停注后计数不再增加，仍可自然出现候选字。

**验证边界**　结果仅代表本组中文续写和该运行环境，不能推断短问答、Muse、DFlash 5 或 Mooncake 远端复用已通过。部署说明、回执审查工具和汇总证据见原 ZIP。整包 SHA256 为 `05c0d8ee9fb45284adcfeee86295046d9d849e73eb729b69a69130926cc32949`。

本轮的“生僻”采用复杂字形和排除常用字的筛选口径。它不衡量具体语料中的实际字频。现场无需手填字符、Token ID 或模型专用 JSON。相同汉字在不同模型上可能占一个或两个 Token。触发增强、首段胜出、完整字符进入正文三个结果分开判断。

## 正式定位与触发条件

**注入位置**　主模型采样参数处理入口（MRv2 的 `Sampler.apply_sampling_params`）。普通生成从 [Sampler.sample](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/sample/sampler.py#L207-L285) 调入，MTP 或 DFlash 线性验证从 [RejectionSampler._verify](https://github.com/vllm-project/vllm/blob/v0.32.0/vllm/v1/worker/gpu/spec_decode/rejection_sampler.py#L230-L268) 内部调入。这里引用 vLLM 0.32 作为源码示例，现场以加载的镜像为准。

**方法**　按生成历史和可用候选进行条件式 logits 偏置。这是 DemonCAT 的实现描述。采样前即使得分领先的全是常用字，只要候选合法，注入器也可主动提高原先靠后的候选分数。首段尝试使用按请求、位置和种子生成的触发判定。high 的新尝试阈值是 36%，不代表最终命中率。本模型在准备时完全没有可用的单、双 Token 候选则报告不可用。若没有足够生成余量，不开双 Token；若缺少合法候选、接近停止词或候选分差过大，本步可能原样通过，或虽已改分但没有改变选词。短回答仍可能完全正常。

## 从启用到停注

```mermaid
flowchart TD
  A["开发期 · Unicode Unihan 17<br/>基本汉字区，至少 18 画，排除常用字及相关变体"] --> B["生成随 wheel 安装的候选字库"]
  C["dcat inject · 客户端配置中的别名和端口"] --> D["本机 /collective_rpc → Worker Extension"]
  B --> E["准备 · 按本实例 tokenizer 检查六种中文前缀追加<br/>要求追加可逆、原前缀不变、排除特殊 ID"]
  D --> E
  E --> F["建单 Token 池及双 Token 首段到后缀集合的映射"]
  F --> G["新请求 → 主模型 forward → compute_logits<br/>裁剪词表及应用本轮掩码"]
  G --> H{"MRv2 这一批有有效草稿吗？"}
  H -->|无| I["原生 Sampler.sample"]
  H -->|有| J["RejectionSampler._verify 内部"]
  I --> K["进入主模型 apply_sampling_params<br/>复制目标 logits，关联请求、位置、历史和长度"]
  J --> K
  K --> L{"有匹配的已增强首段吗？"}
  L -->|有| M["只增强合法后缀集合<br/>本次续写不再抽触发概率"]
  L -->|无| N{"当前位置可新开且本次触发吗？"}
  N -->|单 Token| O["按分差增强完整字符候选"]
  N -->|双 Token 且至少剩两个位置| P["增强候选首段"]
  N -->|未触发或不适用| Q["保持原分数"]
  M --> R["限幅，保护停止词、协议符号和禁用候选"]
  O --> R
  P --> R
  R --> S["原生采样参数处理"]
  Q --> S
  S --> T{"本轮采用哪条路径？"}
  T -->|普通| U["贪心或随机采样"]
  T -->|投机| V["原生验证 · 接受、纠正或补采"]
  Z["助手候选和原草稿分数<br/>若无草稿分数则沿用原协议"] -.-> V
  U --> W["按实际返回长度保留本轮结果"]
  V --> W
  W --> X["原生更新请求历史，排除拒绝后缀<br/>若最后位置采中已增强首段，暂存下步预期"]
  X -->|继续生成| G
  X --> Y["调度停止裁剪 → 解码与通道解析 → API 正文"]
  Y --> AA["dcat query → dcat clean → 再查询<br/>全组停注、待续写状态清除、恢复请求复核"]
  classDef changed fill:#fff3db,stroke:#bc6810,color:#4a2a10
  class E,F,K,L,M,O,P,R changed
```

### Qwen4 分词器如何表示同一个字

本次 Qwen4 预检的分词映射中，`龘` 由 `[96339, 246]` 组成，`靐` 由 `[95812, 238]` 组成，`麤` 由 `[96441, 97]` 组成。首段 `96339` 在表中有 21 种合格续写，因此程序不会强制选择 `246`。在当前有效候选中，工具根据原始得分和与本请求、位置相关的扰动排序，每次最多提高 12 个候选，保护停止符和近期词元。若最终恰好选出 `[96339, 246]`，分词器才解码为 `龘`。这些数字仅用于解释本次模型的分词结果，不能用于其他部署或证明某次回答已经生成了该字。

### 双 Token 在哪一步续写

1. **同一次投机验证内**，当前候选位置只能利用本轮前面有效的草稿前缀。只有前一位置确实给对应的首段加过分，才允许对下一位置的合法后缀做条件增强。被拒绝的后缀不推进下一步状态。
2. **跨采样调用**，仅暂存实际增强且由原生采样返回的末尾首段。下次读取引擎的请求历史，要求同一请求驻留、同一身份、紧邻位置、实际历史后缀一致。自然出现相同前缀、请求复用槽位或发生跳步时都不能凭前缀认领。
3. **完整性边界**，正常的停止、原生掩码或竞争候选仍能改变结果。即便两处都加分，也不能据此认定 API 已交付完整汉字。验收统计完整正文、替换字符、空正文和截断，单独记录改分位置与原生采样证据。

### 源码位置

| 位置 | 职责 |
|---|---|
| 构建工具 `tools/service_validation/effect_han.py` | 读取已核对的 Unihan 表，生成 `effect_han_data.py`。构建工具不需要安装在推理节点。 |
| `dcatpfi_tools/effect_worker.py`、`effect_client.py` | 读服务别名和端口，原生 RPC 启停，检查成员回执。 |
| `effect_distribution.py` | `han_tokens` 核对原分词前缀和追加编码，`Distribution.apply` 与 `_ranked` 选择单字、首段和后缀，限幅改分。 |
| `effect_sampling.py` | MRv2 的 `_target_call` 传入改分后的私有副本；`remember_pair` 与 `resume_pair` 核对跨步续写。 |
| `effect_target.py` | 在主模型的验证路径中核对实际位置、有效候选和返回前缀范围。 |
| `effect_channels.py` | 处理可选正文范围、日文假名、韩文音节和西里尔字母。 |
| `tools/effect_body_review.py`、`tools/effect_receipts.py` | 分别核对公开正文与全组启停。 |

以上流程图针对本轮 MRv2 线性投机路径。MRv1 常规生成仍从对应的 sampler 调用进入。外部缓存实读、Muse DFlash 的 TP4 实际生成和异文达成率按目标部署独立复验。

配置文件为 `~/.config/dcat/accuracy_injection_effects.json`。同一时间只启用一种现象。日文假名使用 `effect.script_mix`，韩文音节使用 `effect.script_mix.hangul`，西里尔字母使用 `effect.script_mix.cyrillic`。这些命令影响字符分布，不承诺产生特定语言的完整句子。
