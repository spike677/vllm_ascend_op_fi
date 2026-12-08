# ca21 → ca63 差异摘要

固定目标为ca63/1aa0d59d，465文件，源码清单 `5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`。新增176文件、修改17文件、删除0、同路径逐字节不变272。详细路径、前后SHA和契约关联见[逐文件清单](ca21-ca63-contract-diff.json)及[补丁](ca21-ca63-modified-files.patch)。

主要修改：

|范围|实际变化|本轮核对方式|
|---|---|---|
|帧与消费封口|`frame_evidence.py`、`runtime.py`在sample_tokens完成后封口，保留owner/代际/帧身份|新进程全61项，重审实际消费、完整logits及恢复|
|准入与环境|`contract_runtime.py`新增各组check_bound；inventory/survey读取eager事实，deployment_bindings令非eager保持unknown|每窗口重新探测、绑定和检查开放名字，不复制历史绑定|
|共享控制与Worker接线|`b3_contract_control.py`增加后续组控制路由；b3_engine/extension接入N-rank barrier、释放通知、观测器互斥|新进程底座检查、每项标准clean、双rank审计、失败时整组停止规则|
|参数与logits观测|`parameter_contracts.py`拒绝两个观察器同时启用|R2实际参数改写/消费/物理恢复及后续logits窗口分开取证|
|视觉验证输入|宿主b3_serve为chat内部请求准备视觉输入，验证白名单增加enable_thinking=false|视觉组原profile重跑，不以文本结果代替|
|新增组|后续RoPE、采样、通信、KV及Native观测/关联审查、scope、测试、控制工具|对应窗口在ca63上逐组重跑；Native三行仍各独立窗口|

核心契约关联统计如下。关联采用保守映射，包含构建、测试和工具文件，不能把这些数解释为全部都是产品改动，也不能预先认定是未来失败的原因。

|契约|关联变动文件|其中修改|其中新增|
|---|---:|---:|---:|
|C02|66|10|56|
|C23|37|12|25|
|C36|53|14|39|
|C37|16|14|2|
|C38|37|12|25|

故障数学、配方参数和Native 20/26/41不是本轮修改范围。每个执行窗口启动前重新验证ca63全部465文件；本轮新增的控制、取件、复核和黄区命令辅助工具均在此候选身份之外。

若回归失败，以首次失败原件定位触发点，再对照本清单和该项原来通过时的候选补丁说明因果。先报告，不直接修ca63。得到负责人批准后才出ca64：涉及C02/C23/C36/C37/C38全部61重跑；其余改动重跑影响组加R1。
