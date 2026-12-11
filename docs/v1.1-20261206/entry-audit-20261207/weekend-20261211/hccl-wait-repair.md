# Native HCCL 异步完成修复

w88 在两个 rank 均记录到同一真实 HcclAllReduce 的三个阶段：quantized_before_real_hccl → entry → real_completed，返回码均为 0。但 ProcessGroup 的 Python 返回早于后台 host task 完成，包装立即检查 state 时仍为 2，报 B3_NATIVE_HCCL_REAL_CALL_UNPROVEN；finally 的 disarm 随即被拒，次错掩盖首错，引擎退出。原件没有 clean 和全部 Worker 审计，因此仍为 UNRESOLVED，不能根据事后完成日志改判通过。

修复提交 5b842034。仅 communication.py 和专项测试变化；Native ELF、数学实现、固定预测均不变。包装只调用原算子一次，随后最长等待 30 秒，只有 Native state=3（真实调用返回和 stream 完成）才允许取证、解绑和释放私有操作数。state=1/2 超时或未知状态继续保留引用、不解绑，错误进入现有 C 路径；如果原调用已经失败，清理错误不能替换首次异常。不重放算子，也不以 Python 返回或全设备同步代替 Native 完成证明。

专项 CPU 18 项通过，覆盖异步返回、两个 rank 延迟不同、state=1/2 超时、原调用异常、Native 返回错误、清理失败保留首错。完整 CPU 1159 项通过，4 项服务依赖检查在无设备镜像执行。下次旧镜像验证计为该线的一次重建；再次失败保留并停此线，不无限重试。新镜像只在旧镜像证明修复有效后再做专用窗口。

w88 容器已退出，卡 2/5 无运行进程；这只证明进程已退出、设备可开启独立窗口，不冒充原位恢复。GLM 独立首轮不加载该 Native ELF，按原计划继续。

## 设备前回调核对补充

Native 观测回调在 original 方法返回时读取日志，比 Native.run 恢复执行更早，因此该回调也要等待同一次 Native 完成。提交 9fab2e37 补齐此路径及顺序、超时负例。最终候选为 p3-core-hccl-wait-r2-20261212，专项 CPU 20 项、完整 CPU 1161 项通过（4 项服务依赖检查另在镜像执行）。前一候选仅用于 CPU/安装检查，未上卡；其验证结果不作为本候选证明。
