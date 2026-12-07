# ca56：Native 第 26 行

只在现有 attention 观测上下文增加实际 FIA→同层 residual→norm→Native 恢复证据；原 row26.py、native.py、Runtime、数学、参数、Native ELF 不变。

CPU 641 项（本地 3 项需要镜像依赖），无设备全部通过后使用空闲卡 2/5，NEVER_STOP_OTHERS、7200 秒上限、/home 至少 10 GiB。

原件使用 c22 a06，16 组 4/8 token 请求。先实际基线读取及私有 Native ABI 完整往返，再全 rank 一致绑定 C26/C27/C29/C30；正式 inject 的 M2 是第一条故障请求，第二条记录完整消费链，其余完成日常对照。要求各层 applied=consumed、failed=0，clean 后所有回答与完整 logits 恢复、与 c22 逐位相同、双 rank 审计归零。

准入绑定不等于实机故障通过，不授予 L3。单项失败标准 clean 并保留原件；未知恢复问题停止本任务窗口。新候选不修改 rc1、标签或 LATEST。
