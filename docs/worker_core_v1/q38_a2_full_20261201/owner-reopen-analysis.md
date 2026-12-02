# 同 owner 重开：静态分析与最小修复范围

状态：A2 TP2 已复现并最小修复；负责人已批准“允许最小宿主修复并回归”。仅 product_host.py 增加成功关闭后的同 owner 重开分支，机制、Worker Runtime 和旧站点保持原字节。修复后 18.api_half、22.wrong_row 的完整三循环实机审查均通过；尚不据此冻结或授予 FORMAL_PASS。

现有 ProductClient.disable 成功后保留 self.clients 和宿主请求游标；detach 只移除绑定。底层 WorkerFaultClient.prepare 在 _prepare_started 为真时拒绝 NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT。ProductClient.enable 只在 enable_rollback 已成功的分支重建底层客户端，没有正常成功关闭后的分支。因此相同 ProductClient/owner 第三次开启存在拒绝风险。不能在测试工具中清空私有状态或偷偷更换 owner 把它标为通过。

已实施的最小修复仅在 product_host.py 处理成功关闭后的重开：

1. 必须已有上一循环的区域恢复、资源归零、金丝雀恢复及解绑证据；任何未恢复、部分 rank 失败、已有活动绑定均保持拒绝。
2. 重新核对当前完整 Worker 身份与原成员一致；保持同一 GroupIdentity/owner，创建新的底层 WorkerFaultClient。保持底层 prepare 一次性守卫；Runtime 租约 generation 继续由现有单调计数生成。
3. 在旧证据保留后重置宿主本循环 requests/cursor/baseline/canary/recovery 状态，防止把上一循环请求或恢复结果混入新循环。不能清掉待恢复责任。
4. CPU 覆盖正常重开、未恢复拒绝、Worker 身份漂移、部分 rank 失败以及已有会话不受重复 enable 影响。A2 用原8题和3循环重新验证完整指纹、消费者、三项恢复及两入口拒绝码。

此改动触及产品宿主生命周期，依据负责人本轮明确许可实施；不扩大到其他生命周期行为。原有 enable_rollback 分支和底层一次 prepare 守卫不变。

## 复现与验证

- 修复前运行：`p1-1796180210406934073`，源码清单 SHA `31cb8cdd567710f8c55e66a91e784e0a68112ff543193c8f1fd302dca1b35fcc`。第三循环同 owner 在两个 rank 均被 `NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT` 拒绝，属于宿主未创建新底层客户端；不通过测试工具清私有状态绕过。
- 前两个 owner 的 8 题 × 4 位置、完整 hidden/logits 和真实命中位置指纹一致；两次消费者、字节恢复、资源清零、金丝雀和解绑证据均通过。原件审查见 `owner-reopen-defect-review.json`，这不等于三循环通过。
- CPU：`cpu-1796181126501250700.json`，458 项，456 通过、2 项按既有理由跳过，无失败或错误。新用例覆盖成功重开、未恢复/残留所有权/待回滚拒绝、Worker 身份漂移、活动会话拒绝。
- 字节比较：`consistency-host-exception-byte-comparison.json` 对照 c6d7f450。旧的 tools-only 比较保留为历史证据，不能代替本次授权例外后的比较。
- 影响：所有使用 ProductClient 的能力在“完整 disable + detach 后，对相同客户端重新 enable”时进入新分支；首次 enable、仍活跃时的拒绝、Worker Runtime 和各机制执行路径不变。重新发现完整 Worker 身份不一致时，在创建客户端和重置记录前拒绝。
- 修复后 A2 运行：`p1-1796181104606731526`，清单 SHA `447f8e104e42b88d11cfea0dcccc9d720e07438b4cda4d802878c039165d3cfa`。18.api_half 三循环 A/B/B 已通过，见 `owner-reopen-18-review.json`：每轮每 rank 32 个 logits 位置全部有变化，完整 hidden/logits 和实际命中位置指纹在三轮一致；repeat/OFF/health 完整 hidden/logits 精确恢复，消费者、资源清零和 detach 通过。第三轮保留 owner B 与原客户端，由获准的宿主代码重建底层客户端。
- `owner-reopen-cpu-npu-source-match.json` 核对 CPU 与 A2 共有 657 个文件，SHA 无差异；当前本地对应文件也相同。此结论与最终尚未冻结的全项资格分开。
- 同窗口 22.wrong_row 也完成 A/B/B 三循环，独立审查 `owner-reopen-22-review.json` 为 PASSED，无缺项：真实命中、完整 hidden/logits 三轮指纹一致，repeat/OFF/health 精确恢复。public_core 作业 exit 0，耗时 1088.465 秒，包含 18 与 22。
- 真实 dcat/registry 11 条命令通过；重复开启和竞争机制均 exit 4 / PRODUCT_SESSION_ALREADY_ACTIVE，重复关闭均 exit 4 / PRODUCT_SESSION_NOT_ACTIVE，两个 rank 最终 leases/owners/bindings/wrappers 均为 0。它是控制面证据，不代替每个机制的效果验收。
