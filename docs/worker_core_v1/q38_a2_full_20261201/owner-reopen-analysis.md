# 同 owner 重开：静态分析与最小修复范围

状态：等待本轮 A2 三循环原件确认，尚未修改产品代码。

现有 ProductClient.disable 成功后保留 self.clients 和宿主请求游标；detach 只移除绑定。底层 WorkerFaultClient.prepare 在 _prepare_started 为真时拒绝 NEW_CLIENT_REQUIRED_AFTER_PREPARE_ATTEMPT。ProductClient.enable 只在 enable_rollback 已成功的分支重建底层客户端，没有正常成功关闭后的分支。因此相同 ProductClient/owner 第三次开启存在拒绝风险。不能在测试工具中清空私有状态或偷偷更换 owner 把它标为通过。

若实测确认，建议仅在 product_host.py 处理成功关闭后的重开：

1. 必须已有上一循环的区域恢复、资源归零、金丝雀恢复及解绑证据；任何未恢复、部分 rank 失败、已有活动绑定均保持拒绝。
2. 重新核对当前完整 Worker 身份与原成员一致；保持同一 GroupIdentity/owner，创建新的底层 WorkerFaultClient。保持底层 prepare 一次性守卫；Runtime 租约 generation 继续由现有单调计数生成。
3. 在旧证据保留后重置宿主本循环 requests/cursor/baseline/canary/recovery 状态，防止把上一循环请求或恢复结果混入新循环。不能清掉待恢复责任。
4. CPU 覆盖正常重开、未恢复拒绝、Worker 身份漂移、部分 rank 失败以及已有会话不受重复 enable 影响。A2 用原8题和3循环重新验证完整指纹、消费者、三项恢复及两入口拒绝码。

此改动触及产品宿主生命周期。最新任务明确只改工具、审查器和文档，因此该例外必须经负责人允许后才实施。机制、Worker Runtime 和旧站点不在建议修改范围内。
