# ca54 C15 旋转前参考

CPU 618项（615通过，3项转镜像），无设备618/618。候选未冻结；ca54-pre-rope-w45 已完成，四项独立复核通过，见 ca54-pre-rope-result.md。C21两轮修复后仍在实际写后字节证明处拒绝，本轮阻塞；标准clean和双rank审计已复核，跨块不再开窗口。C15不依赖C21，按单项阻塞规则继续ca54四个pre-RoPE变体。

保留原RopeMode、key_quant、Runtime writer、SlotLedger和Native字节。基线只使用现有RopeMode的私有实例：真实fused调用返回原值，恒等cos/sin重算只生成私有参考，不替换前向。故障时仅观察产品已经执行的参考重算，不额外调用。逐步证明原输入未变、只有cos/sin换为恒等值、参考进入同层真实key_quant、真实writer完整输入字节相符，随后引用C16/C17/C18/C20的实际写读和页释放证据。

固定当前审查过的源码、live函数对象、父模块、旋转缓存、头布局与原writer身份。其他入口、MLA、变化的身份仍拒绝；C15失效不改其他契约。全rank先交换元数据，单rank失败不落部分绑定。外部RPC只接收phase，不接收外部PASS。

四项：kv.key_quant.int4.token_pre、int4.head_pre、fp8_coarse.token_pre、fp8_coarse.head_pre。基线先完成真实私有参考与KV绑定，预计9/38契约、14/65可开启。实际故障每项16组请求，正式inject的M2是第1条原件请求；采集第2条真实参考→量化→writer→reader链；standard clean后16组完整logits和回答与c22逐位比较，双rank审计归零。日常账本256条保留限制照实列出，不授L3。

每个窗口7200秒，/home≥10GiB，空闲卡2/5，不停止其他任务。单项对照不一致且恢复完好可记录后继续；共享恢复/分发/捕获失败停止相关窗口。rc1、标签、LATEST不变。
