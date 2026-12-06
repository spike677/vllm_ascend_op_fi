# MindSpeed-LLM训练配置故障

本节仅提供构造方法、预期效果与检测方法，不含服务器审计和历史训练记录。未运行新的训练实验，也未实现训练运行时注入。使用官方训练脚本副本、独立数据缓存与输出目录，一次只改变一个逻辑配置。正式执行前先证明基线训练可运行。

源码核对快照：Megatron-LM 7f4f86c2d878cd7abb72f9de4350a07b039af803，MindSpeed-LLM c7037b26d99fdbdf6e686d92e6aa24eb1664d65e。本次只读访问未取得实际安装的训练源码，全部规则标为“待按实际绑定版本复核”。官方Qwen3脚本SHA与材料相同，但这不能证明本地绑定版本相同。逐文件SHA在upstream-source-index.json。

### 6.1 数据顺序：seed与shuffle

GPTDataset缓存身份由dataset_path、样本数、split身份及random_seed、sequence_length、split、split_matrix、tokenizer等生成MD5；文件名包含该摘要。改变seed会换缓存身份，正常流程生成/查找新的shuffle缓存，不是继续复用原seed的缓存；若新seed缓存已存在会复用它。改变seed不等于关闭shuffle。依据：[megatron/core/datasets/megatron_dataset.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/datasets/megatron_dataset.py)、[megatron/core/datasets/gpt_dataset.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/datasets/gpt_dataset.py)。

关闭样本shuffle的实验：在独立 --data-cache-path 生成与本次配置相符的缓存，备份原shuffle_index.npy，在测试副本中按相同dtype和长度写入恒等索引，再启动读取该缓存；记录原/新SHA和前若干sample ID。只替换最终shuffle index并不取消document index中的文档级随机化，结论应写“样本索引层关闭shuffle”。预期数据顺序及loss轨迹偏离；未观察到变化不能直接判故障通过。依据：[mindspeed_llm/core/datasets/gpt_dataset.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/core/datasets/gpt_dataset.py)。

--no-shuffle由指令微调的DecoderPackedMTFDataset消费，普通预训练GPTDataset没有这条开关路径。还要检查full_shuffle_instruction_dataset，避免后续再次打乱。不能只把该开关加在预训练命令上就声称关闭shuffle。依据：[mindspeed_llm/tasks/preprocess/decoder_packed_mtf_dataset.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/tasks/preprocess/decoder_packed_mtf_dataset.py)。

### 6.2 并行、结构与batch

|配置|构造方法|预期分类与检测|
|---|---|---|
|world_size/TP/PP/CP|在脚本副本构造不整除组合；常规拓扑DP=world_size÷(TP×PP×CP)，DP由框架推导，不直接赋值|启动失败；核对实际参数、组成员和拒绝栈。合法重分片本身不是故障|
|attention heads|令num_attention_heads不是TP的倍数|启动失败；查TransformerConfig参数校验|
|query groups|构造既不是TP倍数也不是TP约数的值|启动失败；合法倍数/约数不能当负例；还须满足heads可被groups整除及模型实现约束|
|层数/PP|在均匀切分路径令层数不能整除PP|启动失败；显式非均匀layout/首尾stage分配有独立规则，不能套用一条整除式|
|GBS/MBS/DP|令GBS不能被MBS×DP整除，关闭decrease-batch-size-if-needed|启动失败；该开关开启会自动下调实际GBS，可能记录日志而不中止，须核对running GBS|
|序列与位置|故障候选将max_position_embeddings设小于seq_length|结果依版本和位置编码类型；见下方限定；记录实际启动判断及长序列行为|

并行和均匀切分依据：[megatron/training/arguments.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/training/arguments.py)；heads/groups依据：[megatron/core/transformer/transformer_config.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/transformer/transformer_config.py)；batch依据：[megatron/core/num_microbatches_calculator.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/num_microbatches_calculator.py)；MindSpeed非均匀分配扩展依据：[mindspeed_llm/training/arguments.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/training/arguments.py)。

本次上游核对发现一处版本差异：当前Megatron的max_position_embeddings≥seq_length硬检查限定learned_absolute且未启用旧RoPE开关；RoPE/YaRN较小值可能只警告。基线仍建议令前者不小于后者，但不能写成所有版本、所有RoPE配置都必然启动失败。实际绑定版本未取得，故该实验分类须现场复核。query groups“倍数或约数”也只是其中一个约束，不能省略heads/groups整除检查。

### 6.3 优化、环境与checkpoint

|配置|构造方法|预期效果|检测方法|
|---|---|---|---|
|学习率|同时把峰值lr和min-lr按同一倍率改变，例如两者均×10，其他曲线参数不变|效果偏离；严重时NaN/Inf或loss震荡|逐step记录实际lr、loss、grad_norm、loss_scale和非有限次数；与同seed基线比较|
|优化器|在副本中单独改变weight_decay、clip_grad或Adam beta|效果偏离或运行异常，不保证立即失败|核对最终参数和梯度/权重统计，重复基线及配对训练曲线|
|长序列/batch|提高序列或MBS而保持其他项固定|可能OOM、吞吐下降或梯度轨迹变化|退出码、OOM堆栈、峰值显存、实际GBS；不能只以慢判失败|
|环境/路径|在专用测试环境使用无效设备映射、不可达会合地址、冲突端口或不存在的tokenizer/checkpoint副本路径|启动失败或运行异常|保存启动参数、各rank退出原因和完整堆栈，不修改正在工作的服务|
|checkpoint|在副本构造缺失分片、拓扑不匹配或省略optimizer/RNG恢复|启动失败，或恢复后效果偏离|核对checkpoint身份、分片、step、lr、优化器和RNG状态；不改原checkpoint|

学习率应同时调整上下限，是保持曲线比例便于归因的实验选择，不是框架强制。官方脚本同时配置lr/min-lr与decay，依据：[examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)。其他配置项的定义与校验依据：[Megatron参数定义](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/training/arguments.py)与[MindSpeed参数扩展](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/training/arguments.py)。

### 6.4 记录与恢复

每次保留原/改脚本、参数diff、Git与镜像身份、缓存SHA、实际并行拓扑、样本ID、loss/grad_norm/lr、退出码和恢复基线结果。分类只用“启动失败、运行异常、效果偏离”；效果偏离常为exit0。当前只给方法，没有训练故障实测通过项。恢复时使用原脚本、原缓存和原checkpoint重新运行，输出进入新实验目录。
