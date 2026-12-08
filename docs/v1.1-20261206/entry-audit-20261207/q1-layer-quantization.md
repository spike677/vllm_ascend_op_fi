# Q1：逐层量化表

仅元数据；未下载或加载权重。完整路径及计数见 q1-layer-quantization.json。
|层|Attention|投影|路由专家|共享专家|门控 residual|
|---:|---|---|---|---|---|
|0|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|1|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|2|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|3|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|4|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|5|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|6|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|7|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|8|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|9|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|10|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|11|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|12|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|13|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|14|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|15|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|16|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|17|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|18|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|19|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|20|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|21|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|22|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|23|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|24|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|25|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|26|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|27|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|28|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|29|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|30|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|31|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|32|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|33|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|34|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|35|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|36|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|37|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|38|linear_attention|GDN 投影 FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|
|39|full_attention|QSA q/k/v+indexer W8A8；o_proj FLOAT|256×3 W4A8_DYNAMIC|FLOAT|FLOAT|

LM-head、embedding 为 FLOAT；PLE 表为 INT8_SYM（独立 group-32 格式）。MTP 不配置 speculative_config 时不启用；权重目录含 MTP 不等于运行 MTP。

现有 C32/C33/C34 的量化权重范围依赖已审角色和真实消费。QSA 的 W8A8 q/k/v/indexer 是新角色候选，不能直接替代现有 o_proj 范围。当前可直接宣称覆盖的权重名字为 0；物理快照协议有复用潜力，仍需逐格式验证。
