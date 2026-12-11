# w65 启动拒绝及修复范围

w65 是 w64 的一次有原因重试。窗口已关闭，未执行故障注入；原件已回传并校验。首次错误为 TP_DBO_STARTUP_UNPROVEN，两个 Worker 的 tp_startup 均为空。不是 DBO 已开启的证据，而是初始化只挂在通信能力分支上。

同时审查启动目录发现：Qwen4 MoE 的显式协议被生成器 MLP 通用分支覆盖为 GLM 协议；框架 Qwen4MoeConfig.from_dict 将制品 qwen4_moe_text 转为运行时 qwen4_exp_text，旧检查比较了制品名。

修复：生成器保留显式协议；HC/QSA 绑定检查使用有源码依据的运行时配置名；TP/DBO 状态初始化移到 Runtime 公共初始化，仍读真实配置和 ubatching 状态，不伪造证明。未放宽控制器的 no-DBO 检查。

新增最终生成结果回归及无通信能力启动测试。251 条显式协议生成后逐条一致。完整 CPU 发现 7 个既有模拟 NPU 测试的启动依赖问题，正在逐项核对；通过全部门禁后才允许使用剩余一次重建。没有新的实机通过结论或资格登记。

后续：七个错误均来自 test_catalogue_device_guards 的 NPU 标签模拟夹具；该夹具现在隔离 TP 初始化，独立真实配置读取测试仍保留。源码 b00904f4 的干净导出通过 1101 项 CPU（4 项服务依赖转镜像），两个镜像各 17 基础 + 280 核心检查全部通过。候选 p3-core-qwen-live-r5-20261212，清单 SHA 868593a42dffff47a7e9bb53e0f6e82444f50dcd6eb3a76d149fff2f4cfb2c5b。w66 使用本轮最后一次重建预算。
