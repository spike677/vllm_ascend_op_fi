# B.1 参考宿主：最终连续请求与增长实测

A2 / Ascend910B4 / vLLM 0.26 / CANN 9.1 / Qwen3.8 W8A8 / TP2，卡2/5。此页记录最终源码的压力与增长子项；整包演示、未验证环境及独立解包状态以发行审查记录为准。

源码清单 SHA256：`29ca269319a02498f38cb3494fb4595098a62737ef864f30ffb9c578d9eaeaa2`。参考宿主源码提交 `ecaf7d6d`。

18 和 row14 各31请求；row2、row12、row21、row40各5请求。全部完成真实请求、clean、OFF精确一致、字节恢复、资源清零、金丝雀、零租约审计。逐段及完整记录SHA已独立核对。LM-head非目标rank零写入以词表归属守卫证明，整组必须存在实际写入。

| 机制 | 请求数 | 最大 query 字节 | 每请求最大增长（rank0 / rank1） | 16 MiB前估算累计请求数 | 建议最迟clean的累计请求数 | 最大disable回复字节/rank |
|---|---:|---:|---:|---:|---:|---:|
| 18.api_half | 31 | 7234 | cursor增量 | — | — | — |
| external.row14_int8_token_post | 31 | 4120 | 128401 / 128412 | 130 | 79 | 7957495 |
| external.row2_faulty_requant | 5 | 2315 | 4151 / 4187 | 4006 | 2244 | 49935 |
| external.row12_lm_head_weight | 5 | 2396 | 4875 / 1880 | 3440 | 1927 | 54516 |
| external.row21_param_perturb | 5 | 2315 | 3993 / 4029 | 4163 | 2332 | 46405 |
| external.row40_in_block | 5 | 2391 | 324030 / 324030 | 51 | 29 | 3242059 |

预算是每rank 16,777,216字节的宿主快照预算，不冒充HTTP/HCCL的硬传输上限。70%时query提示；超过预算query结构化返回exit 5，仍可clean。上表依据相邻请求最大观测增量估算，建议值对剩余增长加25%裕量并取两rank较保守值。仅适用于本次短prompt、4个生成token、同一站点配置；其他长度不能直接外推，必须以实际query字节提示为准。超过时先clean，再重新inject。

现有CLI传输限制见`dcatpfi_tools/product.py`的`LIMIT = 16 * 1024 * 1024`；新参考宿主控制回包另限256 KiB。Worker collective RPC的真实最大可传输字节数未通过破坏性压测求得，因此表中给的是达到宿主安全预算前的估计，不是底层传输失效点。五类均保留关闭回复的实际大小，不能把关闭所需空间忽略。

固定请求：`Sort these numbers in ascending order: 9, 2, 7, 1, 8, 3. Answer only the sorted numbers.`；temperature=0、seed=42、max_tokens=4。增长测量不请求概率JSON，以免预期NaN效果妨碍读取文本；恢复证明仍由现有完整金丝雀提供。

关闭回复包含恢复证据，实测约为最后query快照的两倍；不把这一增量当成另一次用户请求。clean不先query，不受query展示预算阻断；底层通信失败仍按原恢复协议隔离，不宣称必然恢复。

**持久类宿主回包有上限、证据落盘；Worker到宿主的临时快照仍随请求数增长，v1.1给持久类query加cursor分页。**

CPU门禁：767项，765通过、2既有理由跳过。8 rank × 1000请求：query为6508/6548/6619字节，保留内存62394/71403/73831字节，8000条记录落盘；超限后clean、70%提示、未知rank、单rank失败、B/C归档保护均有CPU回归。NPU另通过18和row14的零请求开启/关闭，两个rank都确认零写入并精确恢复。

本页不是端到端内存固定或任意请求形状的容量保证。完整逐rank增长、归档SHA与计数见同包`reports/independent-review.json`的`reference_host`。
