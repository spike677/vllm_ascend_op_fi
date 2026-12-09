# 单机卡 2/5 的 PD 分离：只读可行性核查

结论：两张卡足以安排两个 TP1 实例的方案，镜像中也有 connector/proxy；但目前不能宣称这台 A2 的 1P1D 链路已跑通。未启动模型、未初始化传输引擎、未注入。核查结果与源码 SHA 见 `pd-readonly-facts-20261209.json`。

| 核查 | 0.26 固定镜像 | Qwen4 固定开发镜像 |
|---|---|---|
| Ascend connector | MooncakeConnector、Hybrid、Layerwise，另有 AscendStore/LMCache | Mooncake Pull/Push/V2、Hybrid、Layerwise、SFA/D2RH 等 |
| 依赖包位置 | mooncake、llm_datadist 可被解释器定位 | 两包均可定位 |
| proxy/示例 | offline_disaggregated_prefill_npu.py、load_balance_proxy_server_example.py、部署指南 | 上述示例及 launch_single_node_pd.py |
| 单机 TP1 的源码入口 | 指南参数可配置 TP；没有本机 TP1 运行证明 | 单机 launcher 的 --tp-size 默认 1，可分别指定 P/D 设备；示例说明本身是 A3 TP4+TP4，不能当 A2 TP1 实测 |
| 传输初始化 | Mooncake TransferEngine 使用 P2PHANDSHAKE / ascend 后端 | 同样使用 ascend 后端，新增缓存注册/注销等处理 |

包能定位不等于原生依赖可加载，也不等于卡间传输成功；本次没有调用设备传输 API。源码中 ZMQ 的 TCP 控制消息不证明 KV 数据面可走普通 TCP，不能据此宣布 SYS 拓扑可用。

`npu-smi info -t topo` 实测卡 2 ↔ 卡 5 为 **SYS**（跨 PCIe 和 NUMA 节点），不是 HCCS。两卡 CPU affinity 分别 0–31、64–95。需要后续获批窗口验证 ascend 后端在此卡对上的设备内存注册、实际传输、校验和完成事件；不能把普通 HCCL 两卡通信通过直接替代 Mooncake KV 传输证明。

Qwen3-0.6B 单卡 TP1 的模型规模适合做小模型候选，这是容量推断而非本次实测。对 `/home/models`、`/home/haoran/models`、本项目目录三处的有界只读查找没有找到其 config；不据此宣称服务器不存在该模型，也没有下载或读取其他任务私有挂载。模型路径、全部文件身份、实际 attention backend、TP1 ordinary inference 仍需确认后才能安排窗口。

产品层另有一个明确限制：`Group.applicability` 对 TP1 的 `kv_head` 返回 `TOPOLOGY_VALIDATION_REQUIRED`，不是已支持。即使普通 PD 能跑通，也必须单独完成 TP1 KV 归属/生命周期的契约证明；本次不修改这个门禁。

建议顺序：优先在 0.26 核对小模型和普通 1P1D 链路，利用已审的 FIA 经验；如果模型实际走不同 attention 后端，重新证明该后端。新镜像的单机 launcher 可作为工具参考，不复制其 A3/TP4 假设。不自动创建 GPU 窗口。

跨实例控制至少新增以下设计：

1. 全局 session/owner/generation 与每实例 boot_id、TP 组分离，P/D 的 rank0 不能混成同一个 rank。
2. 每次 KV 导出与导入共享 transfer_id、源/目标分配代际、请求映射及数据摘要，登记导出时刻、传输中副本、接收确认和真实读取。
3. clean 先冻结两个入口和新传输，等待各自模型步及全部传输完成；两端分别恢复或失效，再合并审计。单侧 clean 不能向用户报告整体恢复。
4. 迟到包、重传、服务重启后的旧 ACK 不能复活已失效的 KV。失联、缺确认和传输超时保留首次错误并隔离双方相关服务。
5. ordinary inference 对照先证明 P/D 路由与 KV 使用；故障实测以后另行审批，不能把反向重算或完全未用远端 KV 的输出一致当作传输成功。

本报告与 StateLifecycle 草案衔接，不实现跨实例控制，也不扩大当前 V3 范围。
