# 原生启动与暂停归属复核

12 月 16 日，适用于 Qwen4 A2/A3 与 V4.1 A2/A3 已归档的四套源码。当前设备结果沿用原制品身份，尚未完成移除插件后的回归。

## 入口与替代范围

- 正式启动只用原生 `vllm serve`。历史命令 `dcatpfi-service` 不承担这些窗口的启动。另有 `vllm.general_plugins` 名为 `dcatpfi_service`，由 `pyproject.toml` 注册，安装后的 `dcatpfi_tools/service_native.py:16–31` 在每个进程显式检查插件及 PID。
- API 进程可由原生 middleware 生命周期在服务开始及结束时管理 Unix socket、进流与连接，保留单控制权、流式结束和取消处理。Worker Extension 可以直接初始化自身并回传安装身份、有效配置及分片。迁移时应逐角色核对实际加载文件和制品，替换现有 plugin_ready 与 identity 哨兵。两处均不要求改业务端口或降并发。
- 尚缺 EngineCore 的等价接口。两栈 v1/engine/utils.py 第 305 / 283 行启动独立的 EngineCoreProc。v1/worker/worker_base.py 第 339 / 296 行的扩展挂在 Worker。v1/engine/core.py 第 1991 / 1694 行在引擎自身查找 utility 方法。collective_rpc 第 1242 / 1073 行将调用交给执行器，Worker 看不到完整调度队列与缓存池。config/scheduler.py 第 299 / 228 行可替换调度类，但该类没有 EngineCore 的异步批队列和控制入口，替换还会影响原异步实现和现场调度类，不能据此当成等价方案。

## 四份源码的反例

[离线回执](native-pause66.json) 记录文件 SHA、方法行号、CPU 对照和范围。用 tools/weekend_lab/native_pause66.py 对已校验的 v1/engine/core.py 实际方法执行，调度器和设备为替身。两套 Qwen4 与两套 V4.1 都复现以下结果。

1. 已提交的批次未空时 wait 不立即结束。排空后回调请求 synchronize_device。保留这一原生等待能力。
2. 甲先查未暂停，乙先获得暂停，再由甲调用同一暂停。两次返回值均为 None。甲按成功恢复会解除乙的暂停。原生 pause/is_paused/resume 分离调用没有原子占用和持有者凭据。该反例针对直接改用原生方法的提议。
3. reset_prefix_cache 对调用方返回布尔值，缺少旧块索引、重名、别名及活跃读者数。即便返回 true，仍需另证排空和缓存隔离。

## 待负责人决定的最小范围

优先让框架直接提供一个引擎线程上的受限控制接口，完成身份核对、原子取得暂停、按令牌复查排空与缓存、按令牌释放。若目标框架不增加接口，最小例外为只保留引擎进程注册该接口的桥接，应用端和 Worker 仍用原生生命周期。现有 service_engine.py 的 service_boundary 与 fence 是验收对照。保留单一管理面，外部暂停冲突、回调超时、缓存或占用不明继续隔离。仅更换注册名称、导入时暗装补丁、只校验 API 空闲均不满足要求。

此处仅完成源码和 CPU 判别。没有新增例外授权，也没有修改已启动服务。最终入口变化影响两模型全部使用共享控制的变体，需复核四镜像安装身份，并补相关 dcat、CFE、负例、缓存复用、带载切换和清理审计。原机理证据按依赖差异复用。
