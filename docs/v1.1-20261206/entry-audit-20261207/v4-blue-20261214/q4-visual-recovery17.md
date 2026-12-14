# Qwen4 图片实测复核

[94 个原件的汇总与清单指纹](dcat-blue-1214-q4-qvision-r1-review.json) 对应 [冻结输入](dcat-blue-1214-q4-qvision-r1-input.json)。每个 rank 读取 256 个三通道、双时间片、16×16 的 patch。三个项目均核对了 forward_oot 身份、卷积实参、实际卷积输出与同址位置加法的读取，前后权重与原输入一致，撤销后两个 rank 无活动绑定。

|行|改动|故障回答前四个 token 对应文字|关闭后|与三次基线 token 相同|
|---|---|---|---|---|
|16|降精度后用 FP16 计算卷积，未测硬件累加位宽|blue, green,|black, blue,|是|
|17|左上分别补 15，时间轴未改变|black, grey,|black, purple,|否|
|32|仅输入按 E4M3 舍入，权重不变|blue, green,|black, blue,|是|

正式基线三次均为 black, blue,。第 17 行关闭后输出与所有故障注入之前的预热回答一致。第 32 行零写入观察后也出现 black, purple,。因此保留第 17 行基线不一致的事实。撤销、空闲审计和新请求达到服务恢复的条件，未取得概率逐位恢复证据。

退出时 Python resource_tracker 提示有四个共享内存对象等待清理。该告警发生于服务结束阶段，独立于注入租约审计。后续卡位检查不作为共享内存清零证明。
