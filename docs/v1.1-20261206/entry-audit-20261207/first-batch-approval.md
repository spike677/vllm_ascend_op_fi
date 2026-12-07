# A/B/C 第一批范围确认单（替换旧稿）

附件11d7bd49已批准实施；附件39839cdc修订TP依赖。按共享契约推进，不再把“通用20项”当第一批天然容易的集合。

|批次|契约数|依赖|范围与完成标准|
|---|---:|---|---|
|A 注册表、发现规则与公共底座|4|先行|一契约一绑定与角色声明；失败传播；四态/失效；启动/全rank控制/身份失效与C20依赖隔离正负例；TP8+EP只读可定位阻塞，底座不通过全部署禁止inject|
|B 计算、量化、词表和权重共享契约|19|A|角色前提与真实schema/producer-consumer绑定；模型缺前提明确不可用；受影响A2回归；.87通过的绑定经M2与clean恢复才可升级状态|
|C KV、attention与Native现有机理接线|15|A、B中实际被引用的契约|所有权、实际有效行、异步真实读取、原始字节恢复、跨rank拒绝/审计归零；ABI先查后决定重编，不换执行层|

## A 的完整契约清单

|契约|协议|固定层|
|---|---|---|
|C23|实际 TP 组与全 rank 元数据协议|control|
|C36|真实执行步/采样/请求帧|control|
|C37|宿主入口与全局绑定所有权|control|
|C38|clean/fence/audit 的统一关闭协议|control|

## B 的完整契约清单

|契约|协议|固定层|
|---|---|---|
|C01|真实模块返回替换|module|
|C02|结果到数值消费者的关联|dispatch|
|C03|不透明 GDN 数值读取|dispatch|
|C04|量化线性调用及输入角色|module|
|C05|真实 DynamicQuant→QMM 配对|dispatch|
|C06|Prepared 浮点生产与一次消费|module|
|C07|真实 QMM 返回的替换|dispatch|
|C08|LM-head 实际矩阵乘边界|dispatch|
|C09|汇总 logits 到实际采样|module|
|C10|真实视觉 Conv3d 参数与消费|dispatch|
|C13|融合 QKV RoPE 的参数消费|dispatch|
|C14|MLA 预处理内 Q/K rotary 消费|dispatch|
|C15|pre-RoPE 量化参考的只读重算|dispatch|
|C22|真实随机噪声 division 边界|dispatch|
|C24|TP all_reduce 真实发送入口|module|
|C32|INT8 实权重的物理区域写入|module|
|C33|ND scale/词表分片写入|module|
|C34|物理存储快照及 ACL 恢复|native|
|C35|ND 子区域快照与恢复|module|

## C 的完整契约清单

|契约|协议|固定层|
|---|---|---|
|C20|页释放前 drain/restore/free 协议，仅KV依赖|control|
|C11|天然 attention base/view 丢写边界|dispatch|
|C12|实际 FIA 返回边界|dispatch|
|C16|实际新 K/V 写入边界|module|
|C17|调度请求到 token/slot/page 的拥有者关联|control|
|C18|FIA 对真实 KV 的读取|dispatch|
|C19|paged-attention 对真实 KV 的读取|dispatch|
|C21|writer 完成后的同请求错槽写|module|
|C25|Native HcclAllReduce arm→call→disarm|native|
|C26|有主区域 acquire/submit ABI|native|
|C27|consumed→restore→release ABI|native|
|C28|row20 同 storage 临时输入覆盖|native|
|C29|FIA 全部有效行捕获|dispatch|
|C30|row26 residual 整块临时覆盖|native|
|C31|row41 post-writer V 尾部短租约|native|

## 实施顺序及界限

A先做注册表/角色识别/档案及失效、公共底座；B/C的静态和CPU可以并行。设备验证只在底座通过的部署执行，依次选择真正满足前提的共享契约代表，再按依赖图补受影响名字；.87未通过则只回报绑定失败，不给注入命令。A2回归不代替TP8+EP实测。

A的全rank协议要覆盖单rank拒绝、暂停归属、恢复失败、页合法后写以及缺rank；C20缺证仅阻止KV；非KV仍须通过C23/C36/C37/C38。B要覆盖同名不同schema/alias、Prepared错配、词表非owner合法零写、视觉实际forward_oot、GDN条件依赖。C要覆盖错页/错代/超限、真实FIA或PA读取、Native提交/消费/恢复、HCCL不命中和失败全组退出。

底座或共享恢复失败：停止相关部署，保留证据，修复后重验影响依赖；单项缺前提：unavailable+原因，其他依赖已通过的项可继续。不能以减弱检查或跨层代理完成原项。未观察的分支保持unknown。

本批不含：改row39故障数学；20/26/41去Native；拓展固定宽度；自动跨层fallback；新增V4 MoE故障、公共8/库13；rc1.1；Y1原文未到的M7/M8实现。M5现有库与构建工具复用，ABI不合时的受审环境重编归C。

预估工作量按[.87契约预算](onsite87-contract-work.md)逐项记账。现场尚未给出完整绑定，当前不报虚假的“几点完成”或保证65项全适用。先在A只读普查收束未知项，再据实际分支和阻塞报实现/设备窗口估时。

已批准：按A→B→C推进，不打标签、不切LATEST。当前A尚未完成，不能以只读工具通过代替四项底座绑定。
