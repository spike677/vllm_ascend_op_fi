# C22 随机采样契约准备

ca30，等待RoPE实测及独立复核完成后接续。CPU 484通过、3项转镜像；无设备487/487；当前0.26镜像实际random_sample原函数和torch_npu Stream方法协议核对通过。ca29控制器空跑发现通用原件读取器限制temperature=0，ca30只修工具，严格读取a19中temperature=1、seed42的16条原件；两个候选wheel成员字节相同。没有上卡、没有新增实测通过数。

观测实际exponential_的GeneratorImpl身份、有效请求行及q区域；记录真实record_event→wait_event关联；在真实div_处核对原probs与私有q参考、argmax消费者；在原采样函数返回时核对原q字节未变。只读观测不调用随机生成器，不重放采样；CPU对照验证输出、全局RNG和每请求RNG状态一致。外部profiler保留、该次捕获不完整则不绑定。

新适配只接C22；sampling.py的故障数学和参数不改。按实际组全员核对后绑定，缺rank、源函数/流协议变化、消费链或原q证明缺失均拒绝。采样计数合并到真实sample_tokens完成后的同一请求帧，未完成采样的帧不能支持M2成功。独立工具按安装源码重放原件关联，16组baseline/fault/restored完整回答及logits逐位对照c22，标准clean和全rank审计归零后才计入通过。


ca31更新：真实只读回传包含random_sample外的温度div_，已限定观察器记录实际random_sample内算子，不将外部处理当成噪声消费者。CPU484通过+3镜像补验；无设备487/487通过，控制器16组temp1原件预检通过，23:56启动ca31-sampling-w23。ca30未上卡。
