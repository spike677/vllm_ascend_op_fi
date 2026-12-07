# ca55：C25 Native HCCL

CPU 628 项（625 通过，3 项留镜像），无设备 628/628。ca55-native-hccl-w46 已启动，控制器 2233972；卡 2/5 空闲后才启动，/home 77.03 GiB，7200 秒有界，不停止他人、不装隔离。

独立 C25 观测使用 c22 原 ELF：libb3_hccl_quant.so，SHA256 379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17，只读挂载。communication.py、hccl_quant.cpp、Native 区域 ABI、20/26/41 的实现及 Runtime 未改。当前窗口不加载 Native 区域库；该库的三项随后分别验证。

基线先观察真实 TP 调用链及 ELF 的 HcclAllReduce entry，再由全部 rank 预检一致后，在固定控制边界执行私有小缓冲区 arm→真实 collective→disarm 检查。私有测试不等于模型故障验证，不授资格。来源或任一 rank 不一致不提交绑定。

实际故障从正式 inject 开始，验证真实 Native 调用的 quantized_before_real_hccl、entry、real_completed 三条日志同 pid/order/send/count，返回成功；在原 collective 返回、disarm 之前只读提取已有私有量化缓冲区，与独立 CPU 参考逐位核对。调用返回后验证 state=0、buffer_bytes=0、业务原输入未改。C24 入口变体不能代替 C25。

一项 comm.allreduce_quant.native，沿用 c22 a06 的 16 组 4/8 token 请求，M2 即第 1 条故障请求、不重放。第 2 条采真实 Native 消费链；其余请求及 clean 后完整回答/logits 与 c22 比对，双 rank 审计归零。预计绑定5/38、可开启1/65；累计57/65不会因绑定而增加。

源码清单 ddfa4163146422a1706b0e824bc38ce1fa75509c8de5354f9566a5fa9971b6f5；wheel a75868783478f582a46bfd5e2d4a0eda7bcecae213232ca6abdaa0f83d409f1f；上传包 fc8940d8c95620e57a243965349a02b643cc5374529878ac51c217adf414007a。

失败保留原件，标准 clean；共享恢复不明停止窗口。最多两次定因修复，不降低检查。黄区 ca21 两窗口方案仍待负责人审批；本窗口是已经批准的蓝区 C 批，不运行黄区任务。
