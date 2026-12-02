# v1 共享失败边界实施记录

这是 `v1-effective-task.md` §4 的实现记录，不是新的执行单，不代表已经完成 A2 强制失败验收。R1 运行快照不包含本次开发改动。

## 当前边界及合法返回值

| 边界 | 出错位置及可以保留的值 | 无法证明时 |
|---|---|---|
| 前置 Torch hook | hook 调用前原始参数对象；返回 None 保留原输入。发生过原位写入时只能待标准恢复，不能说未写入 | C；不重放生产者 |
| 后置 Torch hook | 本次 forward 已算出的 output；always_call 得到 None 不能当已算结果 | C、保留异常 |
| 算子包装 | 仅本次真实调用已返回的结果；参考重算与真实调用不同，不把参考值当真实结果 | 未获得真实结果就保留异常、C |
| row2/weight_scale 的 QMM 后置证明 | 真 QMM 已执行之后，消费者/输出统计证明失败；保持该次真实返回值并记首错 | 前置 guard 或真 QMM 本身失败暂按 C |
| row14 的 KV producer 后置改写 | 原生 producer 已返回；故障改写/证明失败后保留 producer 的返回值 | 旋转前证明或 producer 本身失败按 C |
| row14 的 FIA reader 后置证明 | 真 FIA 已返回；后续消费者记录失败保留 FIA 返回值 | 任一未完成消费者的恢复不能凭“算过了”补造，标准恢复不通过即 C |
| 采样包装 | 仅本次采样器已返回的原结果；不能重新采样获得替代结果 | 尚未接入的路径按 C |
| Native20/其他 Native | 写入提交前记账；C 调用返回才记完成；后置合法返回接线仍在开发 | 未证明的边界按 C；不能把 C 调用异常当作未写 |
| 通信包装 | 只有证明全组调用顺序一致后才允许软返回 | 当前按 C，保留原异常，可能引擎退出 |

所有“保留结果”只证明可以继续本次前向，不等于 B。B 必须在固定控制边界由全部 rank 通过已有排空、字节恢复、资源清零和新金丝雀证明。失败项始终 FAILED，不获得资格。

## 写入账本

`RegionLeases.write`、`NativeRegions.apply/copy`、持久权重重复写入均在提交真实写前记录 SUBMITTED，真实调用/同步及本地状态更新完成后才记录 COMPLETED。写入途中异常保留 SUBMITTED。账本随 owner/generation 持有，拒绝外来上下文。首次模型失败后拒绝提交新的故障写入，标准恢复接口继续保留自身安全门禁。

当前 qwen38 的已接线 provider 控制方法不吞异常：prepare/register/check/enable/disable 仍走原结构化控制拒绝。只有明示的真实结果后置块能软返回。模型整个步骤没有返回值时保留原异常。失败证据通过 `model_failure` 返回，保留本 rank 的真实租约 owner/generation，不假定各 rank 的内部 owner token 相同。

## 宿主固定控制边界（CPU 已接通，A2 待验证）

持久区 `status/disable` 检查逐 rank 的 `model_failure`，与 enable 时固定的 Worker 和底层 owner/generation 对照。异常由现有 `disable` 执行排空、恢复、资源释放和新请求金丝雀；全部证明成功才全组判 B，失败项仍为 FAILED。无写入的 A 同样要求清理完成。任一 rank 不能恢复、身份不符或边界不可安全返回，则全组 C。

持久区 C 保留 `PersistentIngress` 的关闭状态，`readiness()` 为 503，拒绝普通请求、enable 和释放入口的 detach。部署方必须让所有普通请求经过现有可信 ingress，并将 readiness 结果暴露到服务入口；绕开该入口直连 vLLM 不在此证明内。当前 A2 执行器的部署接线及非持久区 HTTP 防护还需实测，不能仅凭 CPU 将这项写成完成。

`PersistentProductClient.request(metadata)` 是同步串行部署的可信请求边界：提交前检查状态，使用现有 ingress 覆盖实际提交至响应/取消完成；请求 token 已退出后再汇总全部 rank、执行标准恢复。这样恢复不会等待自己的在途 token。B 后开放下一请求；C 拒绝下一请求。首次推理异常不被后续控制异常覆盖。只调用底层 HTTP 而不经过这一边界，不在防护证明内。

## 还未完成的门禁

- C 的实际 HTTP/readiness 与普通推理拒绝接线，以及其他共享站点接线。
- 强制失败工具已限定为本测试套件安装的 BLUE_COMBINATION authority；仅允许 row2/row14、指定 TP2 rank，在真实消费者完成后一次性抛出证明不足，不更改张量或证明。尚待合并窗口实测，不作为普通产品能力交付。
- A2 row2/row14/18/Native20 的强制 A/B、C、单 rank 故障，以及 B 后下一项三循环。
- 迁移 AST 检查只剥离明确的失败边界包装以核对原算法代码未被修改；它不是等价验收。最终 RF 精确指纹复核仍是必需门禁。

未证明的边界按 C 并逐类说明，不阻塞 RF/P5；但不能用这一兜底把已要求的 C 服务隔离、实际产品验收或选定 A/B 正负例标为完成。

固定镜像无设备 CPU 门禁：`cpu-1796219410838591600.json`，620 项，618 通过、2 项带既有理由跳过；运行时 100.744 秒。覆盖逐 rank 底层 owner、单 rank 故障统一结果、恢复金丝雀失败、C 普通请求及新 enable/释放入口拒绝。该记录不代替 A2 强制失败实测，当前不是 RF。
