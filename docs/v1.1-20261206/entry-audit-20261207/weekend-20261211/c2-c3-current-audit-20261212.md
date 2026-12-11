# C2/C3 审计与实机顺序

截至候选 62984cf4，完整 CPU 1139 项通过（4 项依赖交镜像）；两个镜像各 17 项安装检查、331 项核心检查通过，均无跳过。NPU 结论由各窗口独立原件审查，不用 CPU 代替。

| 批次 | 原拒绝范围/真实原因 | 修改后边界 | 提交/验证 |
|---|---|---|---|
| C2 全 Worker 控制 | 以 TP 数据组代替全部 executor Worker 集合 | 控制与审计取 world 实际成员，TP 数据组单独保留；缺 Worker、交叠/不完整组拒绝。CPU 含四个非连续 rank | control_topology；当前候选继承；w75/w76 attention 代表项均收齐全部 Worker，TP2 实测 |
| C2 多请求 KV | 单请求账本不足以证明批量行归属；旧批规划又误将 UUID 代际判作整数 | 用实际 input batch 顺序、CPU query starts、allocator 页和槽位逐请求关联；尾部 padding 不建租约；逐请求独立恢复 | f06e6186 → e2fb7778 → 0d58502b；026 的 w70–w72 预算已用尽，w72 恢复原件截断不能证明闭环；新镜像 w74 使用逐请求计数和有界扩大后的证据容量 |
| C2 attention | 单个 sliding-window/sink 层使整组拒绝 | 仅输出边界逐层排除源码已核对的 window/sink；未知函数、共享缓存仍拒绝。KV 分配/释放仍需完整层组 | ee16f443；w73 alias 32 个位置通过；row28 效果记录遗漏已修复；w75 两项32位置通过，新镜像w76三项各32位置通过独立复审 |
| C3 prefix cache | 启动一律禁用 | daily 专用宿主可开启；验证请求前排空并冷重置；clean 时全部 Worker 执行已有状态重置并回执。未知重置结果隔离 | ae67dfff；24 项针对性 CPU；显式 --prefix-cache 启动工具已备；w77 探针太短未注入；w78 Norm 通过、实际缓存命中4608→clean后0、全Worker归零；权重/logits准入拒绝；w79新镜像Norm/权重通过，缓存5376→0，logits改写前拒绝 |
| C3 宿主 N rank | 历史工具存在 [0,1] 断言 | 当前 P3 宿主从实际身份取 members，控制/输出/恢复均收齐。b3_cli 的 len!=2 只是“未验证环境”提示；旧非 contract B3 KV 的 TP2 守卫未扩权。蓝区仅 TP2 实机 | 四非连续 rank CPU，不能声明 TP4 实测 |
| C3 第26行 | 固定几何与实际 source/destination 不一致 | 从当前父 attention 与 Norm 几何计算并核对；Native ABI 不改 | e6a4e30d/f73b1ae2；w75 实际几何、效果、读取和恢复32位置通过；新镜像w76三项各32位置通过独立复审 |

顺序：w74 新镜像批量KV已闭环，w75的026 attention重试已通过，新镜像attention代表项也已通过，两镜像 prefix cache 代表项已完成；prefix 已证明已准入的 Norm（双镜像）及权重（新镜像）的复用与 clean 重置。prefix 开启下 KV 复用尚未有按请求所有权证明，保持拒绝，不作为 C3 已支持项。每线仍是一重试、一重建预算。

两镜像在本文均指 Qwen3.8 同一制品配 0.26 与新镜像；不是换成 Qwen4 模型。窗口原件保留并记录 SHA，不打标签，不切 LATEST，不做 L3 登记。
