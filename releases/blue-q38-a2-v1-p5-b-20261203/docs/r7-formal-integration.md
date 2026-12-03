# R7 正式登记接线与验证边界

当前是候选接线说明；以 P5-B 的完成索引和逐项实机结果作为交付依据。P5-A.1 的 49 项既有证据不能替代 R7 无许可路径验证。

## 安装与信任

1. 在新的隔离环境安装候选的三个 wheel；已有环境使用 `--force-reinstall`，避免同版本号的旧候选被 pip 跳过。产品包仅从安装目录导入；不要同时把另一份 `src/` 加进 `PYTHONPATH`。`demoncat.runtime` 是 namespace package，多根目录会被 `FORMAL_INSTALLED_PACKAGE_AMBIGUOUS` 拒绝。
2. 由部署方可信 Worker 初始化器取得 `DeploymentAuthority`，固定发行清单中的登记文件 SHA 和三个 Native 库的绝对路径。不能从用户请求或普通控制 RPC 创建 authority、修改登记文件或替换实际身份。
3. 在任何 attach、许可或租约之前，逐 rank 调用 `formal_registration.install`。传入已有 authority、获授权的 operator、登记文件路径及 SHA、实时 `observe_host(worker)` 回调、`postwrite` / `hccl_quant` / `hccl_observe` 三个 Native 路径。回调必须读取本次实际设备的驱动/固件和逻辑设备号，不能返回历史回执的默认值。
4. 按现有 bootstrap 配置真实模型 site，profile 的 mode 为 `PRODUCT_REGISTERED`。先检查所有 rank 的 capabilities：模式、`product_qualified`、会话摘要、逐机制 `admission_record_sha256` 和实际范围必须一致。任何 rank 未登记或身份不一致都不能开启。
5. 宿主连接同一可信 session；普通请求经过 `ProductClient.request()`，持久区域经过 `PersistentProductClient.request(request)`。部署应使后端 API 不可被用户绕过。

正式模式不安装、借用或续期临时验收许可；与验收许可混用会被拒绝。验收模式原许可流程仍保留。

### 验收模式前端不能借用正式 SHA

`registered.cfe` 与正式 `l3.json` 使用实际测试的 authority token。不能把这些记录的 mode 简单改成验收模式，也不能把旧 R6 的部署 SHA 当成本次服务的 SHA。

新组合仍走验收许可时，在可信宿主已经配置 `PRODUCT_ACCEPTANCE_ONLY` session 后运行随包工具：

```sh
python tools/bind_acceptance_frontend.py --socket /可信目录/session.sock --output /可信目录/acceptance-view
export DCAT_L3=/可信目录/acceptance-view/acceptance-l3.json
export DCAT_SOCKET=/可信目录/session.sock
```

该工具只读当前 session 的 list/capabilities，生成 `acceptance.cfe` 和未授予资格的前端记录；不创建 authority、不装许可、不 attach、不 enable。它只导出该 session 实际提供的能力；不同 profile 分别生成。启用时仍需要部署方按原流程安装独立的验收许可。P5-A.1 的两份验收前端文件保留在 `historical-acceptance-r6/`，仅供命令格式追溯，不作为 R7 的资格或当前部署身份。

## 身份与使用范围

登记精确核对硬件原名、驱动、固件、CANN、torch、torch_npu、vLLM、vllm-ascend、模型 config/量化描述/全部权重索引 SHA、TP 和 eager，同时检查实际导入运行库和 Native 字节。当前候选是 BLUE_COMBINATION：A2 / Qwen3.8 W8A8 / vLLM 0.26 / CANN 9.1 / TP2；不是 A3 或 V4 资格。

服务的长度、批次和分块配置只记录，实际准入范围由服务配置产生。L3 中历史 4-token 等范围是已验证工作负载，不是正式模式对所有请求的能力保证。此次 49 项单循环仍使用原固定工作负载，独立记录实际服务政策，并逐项检查命中、真实消费者、fault 效果和 OFF/health 恢复。

该机制只验证过串行请求；开启期间宿主会把并发请求排队逐个执行。绕过宿主入口的并发请求可能触发守卫，使服务进入 C 隔离，需要重建服务。

上述串行说明适用于普通机制。Batch 保留并发请求，仍要求同一真实 decode 批次有至少两个请求；单请求不注入并记录原因。所有权、页面代际、读取排空、字节恢复、金丝雀和资源清零的安全检查均保留。正式模式下不能证明的逐请求归属可标记 unknown，不能伪造精确归属。

## CLI 与回收

`list fault`、`show <机制>`、`inject <机制>`、`query <机制>`、`clean <机制>` 的写法不变，v1 不接受任意数值参数。切换为正式 L3/cfe，并用运行中 session 的 admission token 关联登记记录；不会由 CLI 自动授权未登记组合。

开启失败保留拒绝码；合同拒绝退出码为 4，工具或服务异常为 5。未登记、关闭项、身份漂移、混合许可、Native SHA 不符均须拒绝。C 状态下 readiness 不可用，普通请求和新的 enable 均被拒绝；不能通过删除状态或重复 clean 绕过恢复证明。

验证顺序固定为：完整 CPU → 无设备安装 → Native → 无许可三试点 → 49 项新单循环 → 大配置 dcat 冒烟 → P5-B。大配置检查使用服务上下文 8192、允许并发的部署、超过 4 token 的实际请求，验证宿主排队及关闭后恢复。后续约 20 项范围观察与负责人演示是另一阶段，不冒充本轮全部范围已经验证。

黄区审视包保持原 r1.2；P5-B 完成时统一更新为 49 项。黄区 ELF 语法确认及负责人截图仍是演示执行的前提，不影响当前 R7 验证继续。
