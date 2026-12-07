# C08/C09 LM-head 与采样组

开发候选 ca22（不是冻结 rc1 的 c22）。源清单 `fe6f27e81408213b3b023a30e52e0c125e3b4b544c6f97f2188c34ff5cd4b750`。本地454项（451通过、3项转镜像），镜像无设备454/454通过。只有ca21权重组完整验证与原件复核通过，才启动本组A2窗口。

C08 从真实 LM-head quant_method.apply 的 hidden、weight、bias 出发，核对实际 linear/mm/addmm（包括alpha、beta），读取私有返回到实际TP all_gather的关联。组成员、group_name和本地/全词表大小来自当前对象；只接受经观察和源码核对的alias或合法词表裁剪。矩阵故障仍用冻结数学，实现文件matmul.py不变。

C09 在原有执行边界记录最终compute_logits结果，在真实runner._sample入口读入参。必须有同一步相邻的execute/sample、相同请求行和同一个Tensor；经完整schema确认的cast只延续关联，实际argmax才证明token选择读取。log_softmax本身不足以代替argmax。这一组覆盖原件的temperature=0；随机division属于后续C22。所有元数据只观测，不重放算子、不恢复或改写数值。

运行时增加可关闭的观测作用域和结果通知；观察关闭时原路径继续原样执行。临时apply和_sample包装只接受普通bound method或本runtime自己持有的包装，结束恢复原函数身份。每个rank独立核对后按实际全组成员共同绑定，重启/方法替换/词表和组变化撤销。

A2四项：lm_head.accumulation_precision、logits.random、logits.nan、logits.inf；每项沿用c22同一组16条请求，正式inject内的首条M2请求计作第一条故障，不重复发，不重置计数或随机序号。完整回答和logits比对c22三轮原件，真实消费者、standard clean、双rank审计均需通过。预计15/38、33/65，结果未出前不计通过。

源码字节比较见ca22-byte-comparison.json；配方数学、参数、名称、Native和第39行不变。CPU包含实际linear/gather/argmax、真实HeadMode的私有输出、NaN输入消费、方法恢复，以及缺rank、错组、跨步、错请求行和外来包装拒绝。原始记录仍逐文件SHA封存；失败标准清理、保留首次原因，仅结束本任务窗口。

ca23独立复核4/4通过：1125.717秒、15/38契约、33/65可开启；累计A2故障加恢复33/65。ca22首次M2拒绝的原件和标准清理证明保留，修复与新身份见ca23-byte-comparison.json、ca23-logits-independent-review.json。
