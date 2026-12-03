# B.1 参考宿主：控制回包、证据与恢复

该宿主程序位于 `reference-host/`，导入同包安装的产品 wheel。Worker、故障计算、请求归属和 Runtime 租约协议不变。黄区应使用此参考宿主；自行接线也必须满足以下控制回包、独立关闭、证据存储约束。

本次“Worker不改”的比较基线是B.1候选`f3268027`。与P5-B之间此前已批准的环境准入/前端差异另见交接单及逐字节对比，不与这次宿主修改混为一项。

## 接线

把 `reference-host` 加到可信宿主 Python 路径，分别使用 `dcatpfi_reference_host.clients.ReferenceProductClient`、`ReferencePersistentClient`。参数沿用安装包客户端，另传部署专属 `evidence_root`。使用 `ReferenceSession`，保留真实传输层提供的鉴权 principal，不接受请求 JSON 自报身份。推理后在空闲控制边界拉取证据；B8 必须等并发组排空后调用 `poll()`，不能串行化真实用户请求。

前端设置 `DCAT_REFERENCE_HOST=<解压目录>/reference-host`，使用随包的 `host-entry/dcatpfi-registry`。query/clean 直接连接该可信 Unix 会话；不预先执行 list 或全量 query。clean 的机制名由宿主与当前 active 机制精确比对，不能关闭另一个机制。

query 读取宿主缓存，不等待 Worker RPC；服务端必须允许该控制视图与后端推理并发。更新边界失败时显示 UNKNOWN 和实际恢复状态，不能补零。不可用状态拒绝推理及新 enable；不以输出一份简略视图来掩盖失联或恢复失败。

## 普通机制

使用现有 `demoncat_product_binding('status', cursor=...)` 逐请求拉取，每个 rank 追加落盘后才推进 cursor。内存保留八项累计计数、最近 32 个请求摘要和首次失败。恢复门禁遍历累计证明，早期请求的失败或未恢复标记不会被环形缓冲淘汰。query/clean 的 UTF-8 回包硬限 256 KiB，异常 rank 最多列 64 个并列出剩余数量。

## 持久区的明确限制

**持久类宿主回包有上限、证据落盘；Worker 到宿主的临时快照仍随请求数增长，v1.1 给持久类 query 加 cursor 分页。** 不宣称持久区端到端内存固定。

现有 Worker 的持久 query 没有 cursor，参考宿主在空闲边界接收快照，流式归档后只保留恢复必要字段和汇总。默认快照预算为每 rank 16 MiB，可由可信部署在构造客户端时设置 `snapshot_limit`，不能由用户请求调整。这是宿主安全预算，不声称底层 HTTP/HCCL 存在同样的硬限。查询输出给出实际快照字节数、每次请求最大观测增量、70% 警告、估算余量；预算用完返回结构化 exit 5 / `PERSISTENT_SNAPSHOT_LIMIT_EXCEEDED`，提示先 clean 再重新 inject。

请求数估计只适用于实测的 prompt/生成长度/站点组合：按最大观测增量估算传输预算余量，建议值额外保留 25% 增量裕量且在 70% 前 clean。它不是其他 prompt、站点或 token 长度的保证。大请求必须以实际字节提示为准，不能外推一个通用安全请求数。五类实测数值另附增长报告。

增长按活动期query记录计算；disable新增的恢复证据不计成另一次请求。报告另列`disable_reply_bytes`和关闭/最后query大小比，实测关闭回复约为两倍。query的16 MiB预算和建议请求数不代表关闭RPC具有同样大小，也不保证底层传输无上限。

持久 clean 不调用 query，不读取累计证据来决定能否关闭。它直接执行已有排空和设备读取完成检查、disable 字节恢复证明、unregister、detach、资源归零检查及新请求金丝雀。disable 的 Worker 回复仍可能携带大快照；参考宿主不在该回复上施加 query 展示预算，先保存原件再提取恢复字段。若底层通信本身失败，不能声称关闭成功，保持隔离和 UNKNOWN，交给原恢复协议处理。

首次未被 poll 看到的模型失败可能随 disable 回复到达；参考宿主依据该回复和本次真实恢复证明分类，不额外 query、不重放恢复。C 仍保持入口隔离，不能用“已经关了”绕过原失败语义。

八项计数沿用各 provider 的原口径：持久权重按区域写入计数，不把每次读取重复计为写入；KV 按原调用事件汇总。请求数和快照增量另列。LM-head 非目标词表 rank 的零写入必须在原件中保留词表归属守卫，不能据此允许整组没有实际写入。

## 证据读取、归档和轮换

每个 rank 的追加流按默认 1 MiB 分段，段可跨 JSON 行；`segments.jsonl` 记录每段 SHA256，`records.jsonl` 记录完整证据的区间和 SHA。分页读取独立于控制接口：

```sh
python reference-host/evidence.py page /path/to/session --rank 0 --segment 0 --offset 0 --max-bytes 49152
python reference-host/evidence.py export /path/to/session /safe/export/session.tar.gz
python reference-host/evidence.py rotate /path/to/evidence-root --keep-sessions 20 --max-bytes 5368709120
```

clean 成功且解绑后，生成恢复回执和流式 tar.gz，控制输出带归档 SHA。默认保留最近 20 个可轮换会话，或最多 5 GiB 可轮换归档；两者可配置。进行中会话、B/C 或尚未定性的失败会话在成功导出前不轮换。受保护证据可能使实际磁盘占用超过保留预算；不能为满足预算删除它们。只轮换这个专属根目录中由本宿主创建的会话，不处理其他目录。

5 GiB按压缩归档字节计；用于分页读取的分段原件另占磁盘，轮换时与对应归档一起移除。因此该值不是整个证据目录的硬磁盘配额。部署需要为活动原件和受保护会话保留空间。

测量报告只返回原指标和汇总；大型控制轨迹写入独立文件并记 SHA。数学算法和数值记录不因归档而改变。
