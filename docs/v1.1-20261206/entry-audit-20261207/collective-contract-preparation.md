# C24 TP 入口契约准备

ca32 候选，未发布、未冻结。CPU 492通过+3项镜像补验；无设备495/495通过。控制器预检确认c22 a06的16组temp0、seed42、4/8-token原件及验证请求，在模型启动前截断。等待采样组完成独立复核后再上卡。

当前范围是既有comm.allreduce_quant.entry：真实GroupCoordinator→原all_reduce→设备communicator→同步SUM的torch.distributed.all_reduce。自定义算子分支同时核对完整vllm::all_reduce schema和实际group_name，逐层关联同一操作数和返回。使用当前线程只读profile，不替换框架函数、不重放collective；外部profiler存在时不能产生通过证据。

故障捕获验证私有INT2操作数与独立CPU参考逐位一致、真正进入当前ProcessGroup，调用方buffer未改变；正常模式允许框架原有原地all_reduce语义。观察器只读CPU副本用于证明，不改变故障数学。实际非此同步SUM分支保留unknown，不能靠路由名字解锁。

CPU覆盖真实消费缺失、错误组、调用方误写、外部profiler、自定义算子及直连分支、缺rank和跨rank证明不一致、身份变化撤销；C24绑定不改变C25。NPU只验证TP2，TP4/8没有实测资格。

A2要求：先从现场重建已有18个契约，再建立C24（目标19/38，42/65，不能提前写通过）；16组基线/故障/恢复和c22逐位一致、完整logits双rank一致、applied=consumed/failed=0、标准clean和审计归零。原件封存后用固定候选源码独立复核。

ca31→ca32字节对比见ca32-byte-comparison.json；communication.py、Native20/26/41、配方和参数未变。
