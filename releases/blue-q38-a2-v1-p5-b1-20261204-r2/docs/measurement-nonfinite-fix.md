# r2 非有限值测量修正与复测边界

2026-12-04，文本窗口 `r2-text-1796361708426028539` 的第 40 行故障请求成功，后续测量请求因 API logprobs 含 NaN 而无法序列化为合法 JSON，返回 HTTP 400。工具确实执行了标准 failure-clean；宿主因请求不确定状态返回 `PRODUCT_RECOVERY_REQUIRED_SERVICE_RESTART`，未宣称恢复成功。控制器停止本实例并撤销隔离，原件保留，归档 SHA 为 `a021108db8b540c65359b9ae51527b40049541d0d46623360cd367bce4eb538f`。

该问题的最小修正在可选测量包：不请求未使用的 API logprobs。完整 Worker logits、hidden、teacher forcing、原四题、采样参数及 NLL/PPL 算法保持不变，非有限值仍由完整 Worker 记录统计，不转换成有限值。三个产品 wheel、Native、恢复和准入边界均未修改。

修正源码提交 `78cc352de54c1276678532fc87b356e87c9ea088`，可选 wheel SHA 为 `a9b8a5e87ca63dd9bd99f4eed25334d30cdf6f61d522fe518b97d2d083e387df`。完整 CPU 为 810 项、0 失败、2 项平台跳过；安装产品 494 个文件身份相同；Linux 无设备独立安装后可选包 26 项测试全部通过。独立测试首次缺少历史算法对照夹具和子进程 PYTHONPATH，修正测试工具后重跑通过，保留首次失败记录；没有因此改动 wheel。

先单独复测第 40 行，要求测量、clean、两 rank 资源归零、健康回答及完整 hidden/logits 恢复。随后用同一可选 wheel 重新完成 7/14/18 与 r1 的精确比较及 9 个视觉变体，再继续全部典型行。旧可选 wheel 的通过记录保留为产品开发证据，不混入最终测量包证明。打包器强制全部最终原件使用同一个可选 wheel SHA。

报告如实区分首次请求失败与最终修正版结果，不把“引擎存活”当作恢复证明，不将非有限值位置删掉后计算有限子集的 PPL。
