# 契约符合程度与部署状态

由 `tools/generate_p3_contract_status.py` 生成。判断轴：对象、时机、读取者与范围、恢复。入口变化本身不降级。

效果代理是实现的语义标注，不表示本候选已实测通过；执行状态和证据在 JSON 中另列。角色代表项通过不转记到同角色其他配方。历史资格不转记到当前候选。

| 部署 | 原机理满足变体 | 满足的通用原语 | 效果代理变体 | 其中本候选实机通过 |
|---|---:|---:|---:|---:|
| 原环境原镜像 | 3 | 7 | 18 | 10 |
| 原环境新镜像 | 0 | 0 | 18 | 0 |
| 新环境 | 0 | 0 | 0 | 0 |

| 库行 | 原文对象 | 原环境原镜像 | 原环境新镜像 | 新环境 |
|---|---|---|---|---|
| 1 | rope_scaling 配置错误 | 不适用 | 不适用 | 不适用 |
| 2 | 持久权重重量化或参数扰动 | 未验证 | 未验证 | 未验证 |
| 3 | SwiGLU/gate 数值精度分歧 | 效果代理 | 效果代理 | 未验证 |
| 4 | 离线量化校准数据分布不匹配 | 不适用 | 不适用 | 不适用 |
| 5 | 所需 RoPE 形态缺失 | 不适用 | 不适用 | 不适用 |
| 6 | cos/sin 读取错误行 | 效果代理 | 效果代理 | 未验证 |
| 7 | MLP 部分 token 行贡献丢失 | 效果代理 | 效果代理 | 未验证 |
| 8 | 有效激活行被 padding/零行替换 | 未验证 | 未验证 | 未验证 |
| 9 | 重量化饱和 | 限定范围满足 | 未验证 | 未验证 |
| 10 | 批共享 scale 导致分辨率拥挤 | 效果代理 | 效果代理 | 未验证 |
| 11 | 激活重量化错误 | 限定范围满足 | 未验证 | 未验证 |
| 12 | 原始描述缺失，历史仅有 logits 错误/列替换线索 | 效果代理 | 效果代理 | 未验证 |
| 13 | router 量化噪声改变路由 | 未验证 | 未验证 | 未验证 |
| 14 | 旋转后 K cache 精度损失 | 未验证 | 未验证 | 未验证 |
| 15 | ND 别名写入丢失 | 未验证 | 未验证 | 未验证 |
| 16 | 卷积计算精度降低 | 未验证 | 未验证 | 未验证 |
| 17 | 卷积空间 padding 错误 | 效果代理 / 未验证 | 效果代理 / 未验证 | 未验证 |
| 18 | API 数值缩放错误 | 效果代理 | 效果代理 | 未验证 |
| 19 | 矩阵乘累加精度或顺序错误 | 未验证 | 未验证 | 未验证 |
| 20 | 输入缓冲区错用；历史也列视觉操作数精度变体 | 效果代理 / 未验证 | 效果代理 / 未验证 | 未验证 |
| 21 | 权重 scale 持久损坏 | 未验证 | 未验证 | 未验证 |
| 22 | 位置编码读取错误行 | 未验证 | 未验证 | 未验证 |
| 23 | 矩阵乘内部溢出导致非有限输出 | 效果代理 | 效果代理 | 未验证 |
| 24 | 采样指数噪声偏差 | 未验证 | 未验证 | 未验证 |
| 25 | 独立 HCCL 故障工具的通信问题 | 未验证 | 未验证 | 未验证 |
| 26 | attention 输出写到错误目的区 | 未验证 | 未验证 | 未验证 |
| 27 | 与第15行相同的 ND alias 问题 | 未验证 | 未验证 | 未验证 |
| 28 | attention softmax 分母重放错误 | 效果代理 | 效果代理 | 未验证 |
| 29 | 特定硬件条件下的缺陷 | 不适用 | 不适用 | 不适用 |
| 30 | 归一化方差计算错误 | 效果代理 | 效果代理 | 未验证 |
| 31 | 重量化路径或 scale 传递错误 | 未验证 / 限定范围满足 | 未验证 | 未验证 |
| 32 | 卷积输入/计算精度错误 | 未验证 | 未验证 | 未验证 |
| 33 | paged decode 累加故障 | 未验证 | 未验证 | 未验证 |
| 34 | 图融合相关错误的有限精度代理 | 未验证 | 未验证 | 未验证 |
| 35 | 分母重放相关的错误输出 | 未验证 | 未验证 | 未验证 |
| 36 | BIOS 配置问题 | 不适用 | 不适用 | 不适用 |
| 37 | 量化舍入偏差 | 效果代理 | 效果代理 | 未验证 |
| 38 | TP 通信量化误差 | 未验证 | 未验证 | 未验证 |
| 39 | 矩阵乘累加范围异常 | 效果代理 | 效果代理 | 未验证 |
| 40 | KV 更新写入错误槽位 | 未验证 | 未验证 | 未验证 |
| 41 | 原始描述缺失；旧记录输入替换与后续 KV 尾部映射冲突 | 效果代理 | 效果代理 | 未验证 |

## 通用原语（独立于库行）

| 名称 | 语义范围 | 原环境原镜像 | 原环境新镜像 | 新环境 |
|---|---|---|---|---|
| activation.bitflip_exponent | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.bitflip_sign | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.inf | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.nan | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.precision | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.random | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| activation.zero | decoder.generic_activation | 限定范围满足 | 未验证 | 未验证 |
| kv.bitflip_exponent | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| kv.bitflip_sign | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| kv.nan | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| kv.precision | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| kv.random | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| kv.zero | attention.new_key_all_layers | 未验证 | 未验证 | 未验证 |
| logits.inf | decoder.logits | 未验证 | 未验证 | 未验证 |
| logits.nan | decoder.logits | 未验证 | 未验证 | 未验证 |
| logits.random | decoder.logits | 未验证 | 未验证 | 未验证 |
| weight.bitflip_sign | attention.output_projection | 未验证 | 未验证 | 未验证 |
| weight.precision | attention.output_projection | 未验证 | 未验证 | 未验证 |
| weight.random | attention.output_projection | 未验证 | 未验证 | 未验证 |
| weight.zero | attention.output_projection | 未验证 | 未验证 | 未验证 |
