# A 批底座绑定实现与证据边界

2026-12-07。当前实机状态以 implementation-state.json 为准。ca10、ca11已通过独立原件复核；ca13提交被拒，ca14修正拓扑记录口径并保留原始rank拒因后，四项绑定及四profile复测已通过独立审查。本文不把候选实现写成已完成验收。

## 四项绑定依据

|契约|实际入口及验证内容|关联原件|
|---|---|---|
|C23|Worker实际TP组、`Runtime.exchange`、`Group.checked_replies`；execute前后全rank核对成员、顺序、owner、代际；正式提交前再全rank汇总本地拒绝原因|foundation-report的members、execute_begin/end.metadata_replies；单rank过期、缺rankCPU负例；A2直接拒绝原件|
|C36|实际runner.execute_model、runner.sample_tokens及model.compute_logits；每个有效模型步关联InputBatch实际请求顺序与逆映射，完整logits行对应本轮请求|每rank执行帧、logits_result、sample_begin/end；空housekeeping不算有效步。文本、B8、8K、视觉各有独立请求和响应|
|C37|宿主`Ingress.control`实际排空、仅持有自己的调度暂停；Worker固定方法包装的所有权；宿主恢复调度后生成本次内部回执|host-check的before/after/clean与宿主文件SHA；Foreign pause、单rank拒绝、超时、未知状态CPU用例；实际宿主四profile实测|
|C38|无owner且全部rank审计归零时调用原有`Runtime.clean`；调用两次设备fence并核对前后审计，宿主恢复普通请求入口|idle_clean及host-check；clean前后实际回答和完整logits逐位比较。数值存储写入后的恢复另属C34/C35/C17等契约|

控制契约的PASS表示这组实际入口能按已审控制协议工作，不表示任意故障数学、写入区域或消费者已适配。四项底座通过后，其他34项契约及角色仍按依赖检查；缺证的公开名继续unknown。没有故障开启、没有L3登记、没有验证迁移。

## 内部回执与提交

宿主和Worker之间没有接收用户PASS的接口。专用启动入口创建仅本次进程树继承的随机密钥；不写文件，不放进启动命令、结果或原件归档。它仅认证宿主实际执行检查后生成的内部消息，既不是用户许可，也不改变dcat命令。

宿主只能在排空请求、自己的pause成功、全部rank标准空clean和审计成功、resume成功后生成消息。消息绑定全rank启动身份、各自本地观测摘要、宿主源码身份、一次性nonce和本次流程。Worker还会逐项重算本地事实：安装/模型身份、实际类函数及包装所有权、当前源码、实际组、请求帧与采样、空clean。签名有效不能代替这些事实。

单rank发现源码、模型配置、组、启动身份、请求映射或观测摘要变化时，先参加同一轮元数据收集，整组拒绝；不会让其他rank先提交。先在副本验证四份记录，再全组同意后提交。重复nonce拒绝。客户端传`PASS`、裸绑定、角色或地址均不能登记。

每次开启及能力目录刷新时，核对声明的函数对象、源码文件字节、部署环境、模型配置和实际组。失效后四项底座回到unknown，开启仍须全rank一致拒绝；不会复用其他启动或部署的live绑定。共享契约版本与固定执行层保持原设计。

## C20 与 N-rank

C20不在底座内，只是17个KV公开名的依赖。引擎现有页屏障在TP≠2时跳过安装；页归属与N-rank屏障本身仍待C批实现。正式L3保留TP2限制。

CPU矩阵单独给出65名的逐项状态。TP1通信、B8容量1、实际宽度不符和不存在视觉塔是已证不可用；TP4/8的词表、KV、通信、B8缺拓扑证据是unknown。矩阵里合成的其他PASS只用于规则测试，不能导入到部署。

## 验证身份

- ca10：385项无设备通过；标准空clean前后四profile完整logits一致，完整绑定0/38。
- ca11：390项无设备通过；增加模型/安装身份、实际宿主排空/自有暂停/恢复入口；四profile完整logits一致，完整绑定0/38。
- ca12：396项无设备通过，未开NPU窗口。补齐独立审查需要的源码摘要后使用ca13，不沿用ca12设备结果。
- ca13：源码清单 `b8a7fd63070c7345039de0d2587ba383bc697548c7bdc921eb7542654b53981f`；CPU与无设备396项通过，实机提交拒绝，原件封存于ca13-failure-review.json，不计通过。
- ca14：修正未知组记录归一化，保留绑定拒绝的全部rank回包；候选清单`f00b43023bcf26b934a5f53fc6a8f7a3e2df63a33772a279cdf1e2a217292521`，本地CPU395项通过、3项转镜像验证；无设备398/398通过；A2四项绑定及四profile实测完成，见ca14-protocol-review.json。

rc1产品、Native库、旧标签和LATEST不变。后续B/C按bc-n-rank-plan.md的实际分片、归属和组证据推进；本文件不声称TP4/8设备测试通过。
