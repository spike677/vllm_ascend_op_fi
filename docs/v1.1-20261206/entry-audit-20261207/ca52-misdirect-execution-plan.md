# ca52 错槽启动器修正

ca51 在首次 list 前构建 M2 清单时被合法门禁拒绝：case0/case1 不在 profile 名单，180秒超过120秒上限。双rank无owner、零请求、零帧、审计归零，未开启故障。原件已封存，见ca51-misdirect-failure-review.json。

ca52仅改测试启动器和两个CPU用例，wheel所有成员字节与ca51一致。每个窗口只跑一个变体，均用text profile、120秒上限及该变体c22首条原文。先用真实ValidationRequests构造器做无设备校验，再启动模型。无设备601/601通过。

顺序：ca52-misdirect-in-w43 → 独立审查 → ca52-misdirect-cross-w44。各自7200秒有界，卡2/5空闲才启动，不停止其他任务。两个窗口均先以原跨块长请求完成只读C21双目的关系绑定，故障验证只采用各自原件的16条请求。

实际故障、真实消费、标准clean、16组恢复及完整logits对照、双rank审计仍按ca51执行单。当前累计53/65；ca51失败不计新增通过。rc1、标签、LATEST、产品数学和门禁不变。
