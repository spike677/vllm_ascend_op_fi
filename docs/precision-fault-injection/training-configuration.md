# MindSpeed-LLM训练配置故障

复制官方脚本，每次只改一项，日志和--data-cache-path使用独立目录，不写checkpoint；恢复时用原脚本重新运行。

|序号|故障|构造方法|效果|怎么看|
|---|---|---|---|---|
|1|TP和注意力头数不整除|Qwen3-8B（32头）用3卡，TP=3|启动参数校验失败：num_attention_heads (32) must be a multiple of tensor_model_parallel_size (3)|启动日志报错|
|2|卡数和并行规模不整除|4卡，TP=1、PP=3|启动参数校验失败：world size (4) is not divisible by total_model_size|启动日志报错|
|3|层数和PP不整除|num_layers=5、PP=2，使用均匀切分|启动参数校验失败：Number of layers should be divisible by the pipeline-model-parallel size；合法的num_layer_list非均匀切分不受此均分条件限制|启动日志报错|
|4|GBS和MBS×DP不整除|GBS=63、MBS=1、DP=2；分别不加和加--decrease-batch-size-if-needed|不加开关时参数校验失败；加开关时通过，实际GBS调整为62，改变训练批量。日志原文见表后|报错，或日志里的实际GBS|
|5|序列长度超过位置上限|seq_length=4096、max_position_embeddings=2048|启动参数校验失败；当前版本用RoPE也报错：max_position_embeddings (2048) must be greater than or equal to seq_length (4096)|启动日志报错|
|6|query groups和头数不匹配|32头，num_query_groups=12、TP=1|能通过参数校验；同类不整除配置在首次前向的注意力层出现shape错误（公开issue依据）。本版本只要求groups % TP == 0，TP大于groups时会被拒绝|首次前向报错位置：attention.py的mixed_qkv.view(...)|
|7|并行切分合法但改变了|4卡，TP1 PP2 DP2改为TP2 PP2 DP1|两种配置都通过参数校验；切分方式改变，训练时观察数值和速度是否偏离基线|对比loss、grad_norm、step时间|
|8|学习率异常|--lr和--min-lr同时放大10倍：1.25e-6→1.25e-5，1.25e-7→1.25e-6|可能出现loss和grad_norm偏离，严重时NaN或震荡|每步learning rate、loss、grad_norm|
|9|数据顺序改变|改--seed生成新shuffle缓存；或在独立缓存目录将shuffle_index.npy改为保持格式与有效索引的顺序排列。GPT预训练的--no-shuffle不控制这条shuffle构建路径|样本顺序改变，观察前几步loss差异|shuffle_index.npy的SHA、前若干样本ID、第一步loss|
|10|环境和checkpoint配置错误|设备不可见、MASTER端口冲突、HCCL超时过小；checkpoint路径不存在或分片与当前拓扑不一致|启动失败或运行异常，如HCCL超时、rank退出、加载失败|退出码和各rank报错|

第4条日志原文（保留原拼写）：

```text
decreasing batch size from 63 to 62to keep divisiblity by micro_batch_size=1 * data_parallel_size=2
```

依据与适用版本：MindSpeed-LLM 95cebe91、torch 2.1.0、CANN 9.3.0-rt。第1–5、7条做过参数校验级实测，不表示完成训练；第6条为参数校验实测加[Megatron-LM issue #5755](https://github.com/NVIDIA/Megatron-LM/issues/5755)的首次前向错误证据，本环境未实跑前向；第8–10条为方法，未实测，其中第9条“改seed会改变shuffle”已做函数级实测。较新的上游版本中，第5条仅对learned_absolute检查位置上限，第6条会在参数校验时直接拒绝头数与groups不整除。
