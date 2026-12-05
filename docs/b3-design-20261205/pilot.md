> 最新执行以 [语义范围与两窗口顺序](scope-policy.md) 为准（f0e63623）。首窗口仅 18/2、正常缓存、无 NLL/PPL；旧的尾层/全 cache 方案已撤销，下文未改写段落仅为历史设计。

# B.3 五项日常模式试点

负责人附件 `33edddb3-33e7-4f64-abd9-563f35b99f45` 批准直接实现、CPU 后做 A2。截图线程已在 2026-12-05 22:20 停服，双 rank 审计归零、控制器退出、隔离撤销。B.2 原件和发布版本不变。

| 顺序 | 新名 | 固定配方 | 实际目标 |
|---|---|---|---|
| 窗口1-1 | b3.row18.norm_output | BF16 ×256 | 每层 input/post-attention RMSNorm，排除 Q/K、final Norm |
| 窗口1-2 | b3.row2.weight_requant | INT8 +96饱和 | 全部 full-attention o_proj 的完整权重，1 GiB/rank 上限 |
| 窗口2-1 | b3.row14.key_integer_quant.token_post | signed INT4，token post-RoPE absmax/7/16，nearest-even | 全部 full-attention 新 K 槽位 |
| 窗口2-2 | b3.row3.activation_precision | BF16尾数截断到0位 | 全部 decoder SwiGLU 输出 |
| 窗口2-3 | b3.row23.nonfinite_projection | 最后有效token整行+Inf | 末 decoder 的单个 MLP down_proj |

实现位于 `experiments/b3_pilot_20261205/`，是隔离开发候选，不是发布的 dcat 产品入口。五项试点不授予49项资格。完整验收模式、正式CLI接线及其余配方在负责人审查试点后继续。

## 路径与恢复

- 原语分数值、精度、位级、特殊值。CPU参考不进入NPU前向。
- inject只解析所选配方。普通瞬态使用私有返回值，不暂停调度；专用API串行锁和同步collective RPC保证在模型步骤之外安装/移除hook。每个rank固定前向边界核对序列、请求与owner；C状态在Worker端阻止下一次execute_model。
- 计数在设备上累计，hook不调用cpu/item/tolist/synchronize。query/clean在控制边界读取。消费者按实际算子输入存储关联，不从token数量推断。
- 权重只在启用时改写一次，关闭时对原物理分配恢复，校验包括NZ填充。禁止在身份变化的分配上恢复旧字节。
- KV 只允许专用串行 API、prefix cache 关闭，快照只覆盖本请求新写槽位；真实 writer 与消费者按页面代际关联。旧的整 cache 快照路径已禁止开启，第二窗口之前完成新协议。请求结束释放前完成恢复，不覆盖复用页和后续合法写入。
- 部分rank启用失败时只回滚本owner；未启用的rank返回无事可做。恢复不明时保留本宿主的调度暂停，API readiness不可用，Worker隔离后续计算。
- 23及可能溢出的18使用真实logits非有限计数。只有同参数基线有限、请求关联正确、两rank有注入证据，才返回合法JSON的NONFINITE_RESULT；choices为空，不伪造答案。原始异常和未归因非有限不算通过。

## 完成标准与顺序

1. CPU：数学参考、布局负例、owner、恢复、部分rank回滚、C阻止计算、API响应格式。
2. 同镜像无设备：独立源码包导入、CPU测试、实际vLLM启动参数检查。记录源码清单SHA。
3. A2窗口前：/home >=10GiB；卡2/5可用；只在本任务窗口内隔离已授权占卡任务，单窗口<=3小时；结束撤销隔离，原件保留。
4. 启动 TP2 Qwen3.8 W8A8、eager、prefix 关闭、max_num_seqs=1、正常缓存分配；首窗口只核对 18/2 的真实目标，先发基线。
5. 首窗口每项：4/8 token 基线 → inject 计时 → 无测评的4/8 token故障请求及端到端吞吐 → clean计时 → 同参数恢复请求与双rank审计。不跑 NLL/PPL。第二窗口才比较测评开/关，以及固定前缀参考 token 的 NLL/PPL。
6. 通过需要短回答变化或已证明的非有限结果，加恢复精确和服务继续可用。只改变截断前缀不冒充语义错误。默认全部语义角色；全部范围导致服务错误才在恢复后固定比例范围，保留原件及新 recipe SHA。
7. 比较B.2截图观察值：row2 inject约160秒、row3约100秒、fault约0.3token/s；新旧配方和范围不同，表中标明，不能称同配方性能提升。
8. 五项结果提交负责人审查，获准后才全面铺开。不修改B.2标签、ZIP、LATEST或截图原件。

状态和断点：[pilot-state.json](pilot-state.json)。18/2和优化范围对照已通过A2；14/3/23仍在执行。完整五项尚未闭环。
