# 六款量化模型的首次验证

[量化文件锁](quant17-lock.json) 固定十二份文件的 SHA256。用 tools/weekend_lab/quant17.py --download 可取回配置并按 SHA 校验。各投影记录包含原层号、专家数、量化类型和投影文件摘要。选择方法按组件、层类型、专家量化类别去重。蓝区 A2、TP2、EP2、0.32rc1 实验，使用 dummy 权重，未验证真实制品效果。

|模型|量化配置|选取原层（从 0 起）|首次结果|
|---|---|---|---|
|[GLM-5.3](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8)|W8A8C8|0、3、6|[20 行通过](dcat-blue-1214-glm53-family-r1-review.json)|
|[GLM-5.2](https://www.modelscope.cn/models/Eco-Tech/GLM-5.2-w8a8c8)|W8A8C8|0、3、6|[20 行通过](dcat-blue-1214-glm52-family-r1-review.json)|
|[MiniMax-M3.1-Flash](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8)|W4A8，前段 W8A8|0、3、6|[20 行通过](dcat-blue-1214-m31-family-r1-review.json)|
|[MiniMax-M3](https://www.modelscope.cn/models/Eco-Tech/MiniMax-M3-w8a8-0626)|W8A8|0、3|[20 行通过](dcat-blue-1214-m3-family-r1-review.json)|
|[Kimi-K3.1-Pro](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3.1-Pro-w4a8)|W4A8|0、1、3|[配置加载失败](dcat-blue-1214-k31-family-r1-review.json)|
|[Kimi-K3](https://www.modelscope.cn/models/Eco-Tech/Kimi-K3-w4a8)|W4A8|0、1、3|[算子加载失败](dcat-blue-1214-k3-family-r1-review.json)|

四款完成第 20 行的限定开发验证。首层 RMSNorm 读取前将输入第 63 行暂换为第 62 行。每 rank 一次写入、一次读取，6101 个 BF16 元素变化。故障输出与供体行相同，区别于对照输出。原输入 SHA 恢复、租约清零、包装移除、空闲审计通过。未观察到首 token 变化。仅证明这处真实输入替换，不能推导稀疏选块、长请求、硬件错址或 A3 能力。

K3 两个 rank 均报缺少 aclnnAttnResFwd 或其工作区查询符号。K3.1 在 ModelConfig 要求自定义配置代码，最小配置包不包含该代码。对 0.32rc1 镜像内 vLLM、vLLM-Ascend、Transformers 搜索未找到 KimiK31 和 kimi_k31。K3.1 源配置还包含独立的 dsa_config 和索引器权重，不能通过改名当作 K3。[官方 0.34 的配置适配](https://github.com/vllm-project/vllm-ascend/blob/6e370d61545edfe3afb24e3df5d88ed63ec6e310/vllm_ascend/patch/platform/patch_kimi_k31_config.py) 已包含该类型。未在蓝区运行 0.34。

本轮新增工作按 v1.5 分类。quant17.py 为模型层类型和角色映射，buffer17.py 为组件适配，family_1214.py 与 review_family17.py 为开发执行和复核工具。暂缓后续深入适配，两次启动失败均保留完整栈。
