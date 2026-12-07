# B/C 的 N-rank 分片计划

2026-12-07。依据负责人附件39839cdc。当前A批执行中；此文件是B/C的实现与验证顺序，不是TP4/TP8实测通过声明。正式L3仍要求TP2。

|契约 / 批次|读取的实际信息|执行前证明与拒绝分支|验证与产出|
|---|---|---|---|
|C23 / A、B共用|实际TP、EP、PCP、DCP、PP的成员、全局rank、组内rank、ProcessGroup大小和来源函数；不从回复数量推导组|全员检查成员、轮次、owner、代际、配方身份。单rank拒绝必须参与同一轮元数据收集；缺rank、身份变化、组混用不执行。EP API未初始化保持unknown，不假定EP=1|CPU TP1/4/8+EP、非连续成员；A2 TP2实际前后边界及拒绝证据。C24/25另证真实collective消费者，A的组信息不能代替它们|
|C33 / B|实际LM-head的shard_indices（原词表、added词表、两者padding区间），参数行数、dtype/stride/物理格式、来源对象和存储共享关系|将目标全局token映射到实际区间，再算本地行；不按vocab_size/TP均分。全组检查覆盖、重叠、空分片及目标owner。合法非owner零写入要有明确区间证明；added/padding布局未证实时unknown。tied存储必须按对象与storage确认，不靠模块名字|CPU TP1/4/8的尾分片、padding、零目标rank、重叠/缺口/错成员；之后A2原TP2行为对照。恢复仍引用C35，不改LM-head数学|
|C17 / C|实际attention backend与cache组、K/V局部头数/维度、writer参数、slot_mapping/block_table、请求有效行、页代际、真实reader|读取实际头归属与复制关系；不使用rank%2，也不假定TP大于KV头数时均分。block ID只在所属Worker/cache组/代际中解释，不能用跨rank同号页冒充同一物理页。MLA或压缩KV没有同一契约证据则unknown|CPU分片与复制KV头、非连续成员、过期页/异请求/缺rank；A2真实写读与释放。C20未通过时17个KV公开名不开放|
|C20 / C|引擎真实页回收事件与每个Worker的应答、在途读取和租约状态|先将现有页屏障从固定两rank改为实际组全员协议；全员完成恢复与确认前不能释放。只影响C16/C17/C21/C31及generic KV。未安装屏障不阻止非KV底座|CPU TP1/4/8、单rank迟到/失败/重复/重启、页代际变化；A2页释放与审计。ca35已完成N-rank协议CPU与A2 TP2真实释放顺序验证；TP4/8未做NPU实测，KV故障写入恢复仍待C16–C19|
|C24 / B|实际GroupCoordinator与选中的通信路由、发送Tensor、完整参数/shape/dtype/op、真实all_reduce结果|C23只证明组。融合或custom-op绕过当前入口时保留unknown；不改为另一个执行层。TP1通信机理不成立，明确unavailable|CPU N-rank元数据一致性与拒绝；A2入口消费、原operand不变、clean。TP4/TP8等现场数据，不借TP2结果授资格|
|C25 / C|已审Native ABI、实际HCCL调用的comm/stream/count/dtype/op、arm/call/disarm回执|comm必须关联实际组；缺乏关联时unknown。不修改现有Native机理/ABI，不以Python入口证据代替HCCL命中|CPU N-rank聚合与缺rank负例；A2实际HCCL及disarm归零。仅ABI事实不兼容才另列重编|

B的先后顺序仍是 C01/C02 → C04–C07 → C32–C35 → C08/C09 → C10 → C13–C15 → C22 → C24；C03只在实际消费者需要时引入。C读取已完成的B契约，不复制每个配方的适配实现。

N-rank输出分两层：部署65名状态，以及每个契约/每个rank的事实和原因。TP4/TP8的词表、KV、通信、B8缺拓扑证明时为unknown，禁止开启；完整只读绑定后才可能available_unvalidated并进入M2。TP1通信、B8容量1、实际固定宽度不符等为unavailable。第26行只接受实际[T,3072]→[T,5120]契约；模型hidden_size=5120不是FIA宽度的证明，也不从TP大小猜源宽度。

身份变化：拓扑、模型制品、类/函数、schema、布局、插件、启动参数或Worker重启使相关live绑定失效。C20失效只传播到其17个公开依赖；公共底座C23/C36/C37/C38不通过则所有开启仍禁止。CPU策略夹具使用的合成PASS仅用于状态逻辑，永不作为部署输入或现场资格。

当前证据入口：[TP1/4/8+EP状态矩阵](cpu-topology-65-states.json)、[ca05请求帧片段](ca05-request-frame-review.json)、[ca06双rank拒绝](ca06-foundation-review.json)。当前窗口的状态以implementation-state.json为准。
