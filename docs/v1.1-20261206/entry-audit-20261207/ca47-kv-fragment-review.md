# ca47 KV 原件复核

窗口 ca47-kv-survey-w38 已关闭，耗时 425.819 秒，未注入、未设置隔离。
两个 rank 的 16 层分别有 192 次实际写入全部通过，160 次 decode cache FIA 读取全部通过；另外 32 次 fresh-prefill 属于独立输入路径，未冒充 cache 读取。Engine 请求代际、物理页、slot、block table 与实际算子输入逐次关联。

物理分配块为 1536 token，kernel 块为 128 token，每物理页展开 12 块。ca46 首层每帧失败的原因是观测器临时 slice 的弱身份见证过期；ca47 登记 metadata.slot_mapping 的现有父对象后修复，没有改 slot 内容或注入逻辑。CPU 反例和源码字节对比见 kv-slot-witness-reproduction.json、ca47-byte-comparison.json。

基线 4/8 token 请求与 c22 全量 logits 和回答逐位一致，双 rank 审计归零。原件压缩包 1,887,822 字节，SHA256 2bff387548219dbdca3675a12db6e3afe376778312102b741d9503525e323868；原件清单 SHA256 0634abe1c3a86d944f2cfe838536e3e9d94c88fad973d5a09b77cd1488cda017。

这只证明实际 writer/reader 片段，不授予 KV 绑定，不增加 43/65 的故障加恢复通过数。ca48 增补实际 QKV 参数 loader、源码身份、分片字段和实际 reader 分支配置。PA 未观察不能直接当作不可达，必须结合当前配置与实际源码证明。
