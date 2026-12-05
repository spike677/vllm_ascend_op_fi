> 2026-12-05 状态更正：本文件保留为历史方案与失败调查记录，不是当前 B.2 执行依据。EngineCore 插件缺件已定位，023cc5a3 仅补测试包后的实机试验通过；当前 B.2 已回到单一 vLLM 业务入口。后文的双入口退路及“Worker 迁移暂不交付”结论已撤销，当前说明见 `b2-single-ingress-20261205.md` 和 `b2-delivery-guide-20261205.md`。

# B.2 候选：Worker 恢复边界与验收顺序

本稿记录开发候选，不是 B.2 放行证明。r4 冻结文件和黄区 LATEST 不变。

## 执行边界

持久类沿用原 provider 的 register/check/enable/clean，以及原区域的释放、字节恢复和核验。新增协调器位于真实 runner.execute_model 的前后，每个 rank 按相同序列交换状态。Runtime 的 native owner 和 generation 本来就是 rank 局部值：首次公共边界锁定整组对应关系，此后逐 rank 核对，不能强求两个 rank 的 owner 字符串相等。

失败发生在能够返回已计算结果的既有 hook 时，不重算模型。在本步完成、设备 fence 和所有 rank 到达后，调用既有 clean。全部 rank 的排空、字节和资源证明齐全才记 B；原请求仍记失败，query 保留受影响请求 ID。之后的模型调用读恢复后的数据。Worker 已恢复不等于宿主的 Runtime 绑定已经释放；用户 clean 仍完成 disable、unregister、detach。

不能返回合法结果、组交换失败或者任一 rank 不能证明恢复时记 C。Worker 拒绝继续计算，宿主 status/readiness 标 recovery_required；引擎可能退出，不能保证继续返回普通业务结果。这类实例不得继续接业务，需隔离并保留原件。测试不以“进程没被主动杀死”代替恢复证明。

多请求帧先恢复、停写并记录跳过，不在多个请求之间尝试分摊持久注入。已部分跳过的请求后续步骤继续跳过，直到新的单请求才重装原 provider。每次暂停段的原始证据保留；不把重装计作新资格。普通单请求 site 对不支持的混合、分段或缓存帧也记录跳过；没有写入、没有采样的取消请求不能伪造输出。

## 推理入口与控制

业务请求直接发 vLLM HTTP API。控制调用复用固定镜像的 pause(mode=wait, clear_cache=false)/resume，等待在途请求完成，不 abort 请求、不清 prefix cache。不创建 inference.sock。status/audit 使用独立控制接口。测量由 dcatpfi-effect 显式发起；验收窗口专用，不同时接外部业务。测量工具不接管注入生命周期。

启动时 TP 非 2 显示逐项不适用，不生成 TP4 资格；B.3 的 N-rank 开启不混入此版本。B8 的启动采集核对全部实际 rank，但其 TP4 注入仍不放行。

## 登记与身份

MEASUREMENT_RECOVERY_V2 不声称自动金丝雀已通过。登记必须关联当前实现、部署、owner、循环、两个 rank 的 SHA 原件，重新核对完整 hidden/logits 的 baseline、repeat、off、health 和真实新请求 ID。压缩基线从有 SHA 的原件目录解析，篡改或缺件拒绝。旧协议仍保留原自动金丝雀门禁。

本轮不修改 fault_injection 机制数学或 Native 二进制。共享 Worker、宿主和登记路径已变；完整 CPU、无设备安装、五种 profile 共享路径通过后，49 项在最终同一身份下重新登记。测试工具变化与产品变化分别记录，不借显示层等价迁移沿用旧结果。

## 第一个 A2 窗口

工具：tools/b2_business/prepare_row14.py、row14_window_test.py、b2_fixture.py。测试扩展仅通过已存在的本地可信初始化接口授权，强制失败模块来自验收工具，均不进入三个产品 wheel。不安装历史正式登记表；先测缺许可拒绝，再装当前候选验收许可。

顺序：安装来源核对 → 缺许可和审计 → baseline/repeat → dcat inject → 仅 rank1 在真实消费者完成后主动失败 → query 核对两 rank 的 B 和受影响请求 → clean → off/health 精确恢复 → 三个正常循环（第一循环 31 条请求），逐次审计归零 → 撤销许可和隔离。读取真实 HTTP 响应与 Worker 原件，不用布尔摘要代替字节比较。

窗口启动前 /home ≥10 GiB，最长 6900 秒，卡 2/5，结束撤销隔离。随后完成文本普通/Native、B8、8K、视觉和通信共享路径。持久路径实机修复次数从 0 计；两次修复仍失败时先通知负责人再走已批准退路。

## 冻结条件

仅经证据确认的旧机制 D 类限制最多三项可关闭后冻结。工具失败、未完成项、共享路径 C 类缺陷均不能算 D。row40 非有限 logits 是已批准效果，不自动记为失败。08:30 只汇报实际进度，不停止登记，也不跳过门禁。

## A2 首轮发现与修复

窗口一在缺许可拒绝后重新开启时，持久宿主漏了单次 prepare 客户端重建。修复只在全部 rank 回滚释放已证实、旧客户端无 attachment/ownership、Worker 身份不变后重建，保留组 owner 和证据落盘。窗口二已证明该重开成功。

窗口二首次执行前，provider.query 要求已锁定 TP 组身份，但协调器原先在 query 之后才做首次组核对，导致无写入停止。第二次修复在第一次 before 边界先完成全 rank 身份核对，再读取 provider 状态；所有恢复、字节和资源门禁保留。实机恢复验证仍待重跑，不能用无写入 clean 成功代替强制写后恢复。

两次修复后若持久 Worker 实机路径仍失败，按负责人已批准的宿主入口退路处理。两轮原件和 SHA 分别见 b2-row14-window1-review-20261204.json、b2-row14-window2-review-20261204.json。


## 23时后修订：触发已批准回退

本文件前文的 Worker 迁移方案经两次修复仍未通过 A2，不作为 B.2 放行方案。实际交付路径以 `b2-host-fallback-20261204.md` 为准。原候选 023cc5a3 的 CPU 通过不能替代其 A2 失败。
