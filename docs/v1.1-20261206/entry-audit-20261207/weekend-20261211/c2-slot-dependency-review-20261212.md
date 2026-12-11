# C2 槽位账本依赖审查

f06e6186 的 SlotLedger.capture 在读取旧字节及增加租约之前新增槽位冲突检查。检查按实际存储地址、步幅和元素宽度计算区间，跨请求、跨站点、别名视图不能同时租用同一字节；不同 K/V 区域和 padding 保持区分。原有同请求代际、存储身份、合法覆盖和恢复顺序未改变。

C21 精确源码锁拒绝了这次变化，首个完整候选的 7 项错误全部为 KV_MISDIRECT_SOURCE_UNREVIEWED，未进入 NPU。修复不仅更新 storage 的已审查 SHA，还把 kv_slot_ownership 的 regions、overlaps、check 三个函数纳入源码和对象身份校验；函数被替换时撤销 C21，不撤销无关契约。22 项定向回归通过，b7d15a83 干净导出完整 CPU 1118 项通过（4 项服务依赖待镜像补验）。失败候选保留。

多请求当前仅完成 key_quant 接线，按实际 prepared 行序划分请求，逐请求租约与释放，不重放真实 writer。misdirect、native KV 仍明确拒绝多请求，不宣称已经支持。逐层 attention 排除及双镜像实机回归仍待完成。
