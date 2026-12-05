# B.2 启动能力缓存与超时修复（候选）

## 已核实的耗时来源

对比 r4 源码 `fbfe31b4` 与 B.2 `0495e808`：`qwen38/bootstrap.py` 将一次性的 TP2/eager 条件改为 `partition(..., lambda n: environment_assessment(worker,n))`。正式模式每项调用没有复用已有 `actual`，因此 `formal_registration.environment_assessment()` 会再调用 `identity()`，包括真实宿主身份读取。这证明逐项准入增加了重复身份读取；不能把全部 131 秒都归给 TP 检查，技术目标、注册接线等也在同一次 configure 内。

`PersistentProductClient.capabilities()` 每个持久变体都会广播一次 `demoncat_capabilities`，后者生成整份 provider 目录而非当前一项。正式准入中的 `assess_technical()` 对每个目标调用 `observe_callable()`；模型目标重复构建 `dict(model.named_modules())`，并读取函数源文件计算 SHA。只读诊断实测整目录 RPC 为 26–32 秒，但没有逐函数 profiler，因此不声称技术目标核验占据其中全部耗时。

## 本次产品范围

仅 `dcatpfi_tools` 四个文件：`serving_start.py` 的 configure 超时；新增 `capability_cache.py`；`serving.py` 接线；`reference_host/session.py` 的 list 分派。Worker、机制、Native 不变。

初始化能力查询时，在一个只读批次中共享整目录 RPC；各机制仍走原有 capability 提取和核验。批次结束立即丢弃整目录临时响应。随后 list/show 只复用已核验的静态候选；status/query 与动态会话状态仍走原路径。enable 使用真实客户端和未缓存 executor，不使用展示缓存，包括 select 前的能力核验、attach/enable 的准入。

缓存不落盘、不跨宿主实例复用。键包括随机服务实例 ID、两 rank 的进程起点/Worker 起点/模型实例 ID、现有只读 RPC 的实际模型制品/软件/部署字段、Worker 上已安装登记 SHA 和宿主登记文件 SHA。缺 rank、隔离状态、身份读取失败均丢弃旧缓存；变更后重新核验，不能核验则拒绝展示旧结果。正在生成缓存时前后身份也必须相同。

现有身份 RPC 不提供同一 Python 对象内部任意函数热替换的轻量代际。缓存展示不是对任意热替换的实时技术证明；inject 的完整目标检查始终保留，热替换后必须重新启动受控服务。此次不增加 Worker RPC，也不修改 Worker 身份或重复现场读取逻辑。

## 验证与发行门禁

定向 11 项通过，包括 Worker 重启、登记变化、模型身份漂移、缺 rank、读身份失败、读期间漂移、权限及 schema、缓存副本隔离、inject 不使用缓存。完整 CPU 已执行 934 项：932 通过、2 项既有平台跳过，零失败；记录 cpu-1796464362775006800.json。安装检查和新字节证明随后固定。

五种 profile 各起一次正式服务，同时完成无许可入口与六代表项完整 logits/hidden 等价检查。分别记录 vLLM 就绪、configure（项数）、控制就绪、首次和再次 list、show、inject、clean。窗口最多 6900 秒，卡2/5单锁，/home≥10 GiB。启动期限是工具预算，不改变产品准入结果。

源 49 项 L3 仍为 `0495e808`，不重新标记为新源码的 49 次新实测。源完整 L3 + 批准的宿主差异 + CPU/安装 + 六项逐位等价 + 五 profile 无许可检查形成审查迁移。完成 ZIP 独立检查后才打新标签。LATEST 和截图服务均等待负责人确认。

## 分开记账

原正式首窗口：启动配置超时，免许可注入未验证，原件 SHA `d4c6c9b39b8a112f660d3f3ac3dd6b40cac5afe498d7e37fa266714ebcc1e1c6`。

只读诊断：configure 两 rank 在 130.985 秒成功，list 工具 300 秒到期；未注入，原件 SHA `c3812c29db859f770a6a6559dfd2eba3d30add8053e2dba7f3f1f27b529b327b`。

超时修复候选的合并队列：负责人追加能力缓存范围后，在 VLLM_STARTING、0 次注入时通过控制器 finally 收尾，隔离已解除。保留机器原始 FAILED/KeyboardInterrupt，不改为通过；人工分类为范围调整中止。原件 SHA `08e42c98a1f8f7116ab9e69dca565102c873e68ce0e44835513ff12cdd305116`。
