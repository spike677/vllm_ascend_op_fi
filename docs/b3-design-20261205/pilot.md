# B.3 五项日常模式试点

负责人附件 `33edddb3-33e7-4f64-abd9-563f35b99f45` 批准直接实现、CPU 后做 A2。截图线程已在 2026-12-05 22:20 停服，双 rank 审计归零、控制器退出、隔离撤销。B.2 原件和发布版本不变。

| 顺序 | 新名 | 固定配方 | 实际目标 |
|---|---|---|---|
| 1 | b3.row18.norm_output | BF16 ×256 | 全部文本 Norm，包含 fused Q/K；预计161，以双rank现场 census 核对 |
| 2 | b3.row3.activation_precision | BF16尾数截断到0位 | 全部64个文本SwiGLU输出 |
| 3 | b3.row2.weight_requant | INT8 +96饱和 | 最后两个full-attention o_proj的完整权重 |
| 4 | b3.row14.key_integer_quant.token_post | signed INT4，token post-RoPE absmax/7/16，nearest-even | 最后两个full-attention的新K |
| 5 | b3.row23.nonfinite_projection | 最后有效token整行+Inf | 全部真实文本量化投影输出 |

实现位于 `experiments/b3_pilot_20261205/`，是隔离开发候选，不是发布的 dcat 产品入口。五项试点不授予49项资格。完整验收模式、正式CLI接线及其余配方在负责人审查试点后继续。

## 路径与恢复

- 原语分数值、精度、位级、特殊值。CPU参考不进入NPU前向。
- inject只解析所选配方。普通瞬态使用私有返回值，不暂停调度；专用API串行锁和同步collective RPC保证在模型步骤之外安装/移除hook。每个rank固定前向边界核对序列、请求与owner；C状态在Worker端阻止下一次execute_model。
- 计数在设备上累计，hook不调用cpu/item/tolist/synchronize。query/clean在控制边界读取。消费者按实际算子输入存储关联，不从token数量推断。
- 权重只在启用时改写一次，关闭时对原物理分配恢复，校验包括NZ填充。禁止在身份变化的分配上恢复旧字节。
- 本轮KV只允许专用串行API、prefix cache关闭。控制操作等待所有请求完成，再暂停调度。为选中层的实际K缓存分配保留完整字节快照（每rank合计最多64MiB）；前向只变换新K并交给原生writer，污染由后续token正常读取。clean时已无存活请求，恢复已空闲缓存并逐字节核对。该实现不覆盖并发请求或prefix复用，后续通用页面协议仍需单独实现。
- 部分rank启用失败时只回滚本owner；未启用的rank返回无事可做。恢复不明时保留本宿主的调度暂停，API readiness不可用，Worker隔离后续计算。
- 23及可能溢出的18使用真实logits非有限计数。只有同参数基线有限、请求关联正确、两rank有注入证据，才返回合法JSON的NONFINITE_RESULT；choices为空，不伪造答案。原始异常和未归因非有限不算通过。

## 完成标准与顺序

1. CPU：数学参考、布局负例、owner、恢复、部分rank回滚、C阻止计算、API响应格式。
2. 同镜像无设备：独立源码包导入、CPU测试、实际vLLM启动参数检查。记录源码清单SHA。
3. A2窗口前：/home >=10GiB；卡2/5可用；只在本任务窗口内隔离已授权占卡任务，单窗口<=3小时；结束撤销隔离，原件保留。
4. 启动TP2 Qwen3.8 W8A8、eager、prefix关闭、max_num_seqs=1；初始化后只读核对五项真实目标，先发基线请求。
5. 每项依次：4/8token基线 → inject计时 → 测量关闭的4/8token请求及吞吐 → 测量开启的同请求及吞吐 → 固定前缀参考token的NLL/PPL → clean计时 → 4/8token恢复逐位对照和双rank审计。
6. 通过需要短请求回答变化或已证明的非有限结果，加恢复精确和服务继续可用。只改变截断前缀不冒充语义错误；NLL/PPL仅补充。不达标先扩合法层数，再改同类别参数，每次生成新recipe SHA，保留失败原件。
7. 比较B.2截图观察值：row2 inject约160秒、row3约100秒、fault约0.3token/s；新旧配方和范围不同，表中标明，不能称同配方性能提升。
8. 五项结果提交负责人审查，获准后才全面铺开。不修改B.2标签、ZIP、LATEST或截图原件。

状态和断点：[pilot-state.json](pilot-state.json)。尚无A2通过结论。
