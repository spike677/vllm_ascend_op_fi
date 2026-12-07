# 第41行 Native tail 契约验证

先完成ca59第20行独立复核，再用ca60运行独立窗口。只用空闲卡2/5、不停止其他任务、窗口上限7200秒、/home至少10GiB。

C17/C18沿用实际KV头归属、writer、reader和Engine页面释放契约；C26/C27/C31增加原Native ABI、实际mode5尾部32列改写、真实FIA消费和本步新V字节恢复。冻结native.py、原库、配方及Runtime均不改。

验收：原件a19封存SHA核对；16组4/8token基线/故障/恢复完整回答和logits与c22逐位一致；双rank每层applied=consumed、failed=0；实际lease取证及恢复；最终审计零。缺rank和单rank拒绝不形成部分绑定。

CPU654项无失败、3项等待镜像依赖；无设备后上卡，不据CPU宣称实机通过。预计独立窗口约12分钟，以实际为准。不冻结、不改LATEST、不做L3。
