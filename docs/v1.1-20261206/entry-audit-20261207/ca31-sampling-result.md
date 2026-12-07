# ca31 随机采样实测结果

sampling.noise_bias 的16组请求通过；temp1、seed42、4/8 token，三阶段答案与完整logits和c22逐位一致，真实随机噪声生产、stream/event等待、私有q参考、division/argmax消费与原始q未改写均由封存原件重建。双rank applied=consumed、failed=0，标准clean及审计归零。窗口811.88秒，已关闭。

累计故障与恢复通过41/65；该进程允许41/65、绑定18/38。没有授予L3资格。

原件包：28380786字节，SHA256 f922fb3e3f6523203deb3886455d8a3b86ca732470415f5d0581ac161d0b5e02。
独立复核：ca31-sampling-independent-review.json，固定源码清单 b9f58d8c7525e4795f809ad663808342181f15ae973f9b575d3bda20ed3090ae。

C24窗口继起，实际完成前仍保留unknown；C14 MLA及C15 KV依赖不变。
