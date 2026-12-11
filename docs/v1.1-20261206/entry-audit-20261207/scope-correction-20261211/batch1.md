# 第一批限制范围修复

产品提交 `6d9cff83`，相同证据去重提交 `0d032383`（生成注册表逐值相等）。候选 `p3-core-scope1-r2-20261211`，562 文件；源码清单 `152dd67e49307bbd56482ef1e88f228ffc705bcd53bb9fd32b5902c1946437bc`。

|原拒绝范围|真实原因|修改后的范围|提交|
|---|---|---|---|
|检测到 MLA 后，只许三种 recipe，限制 TP/EP/CP/indexer|MLA 缓存和融合读取需要专门协议；普通 Norm/logits 不依赖 MLA 缓存|删除模型级三项名单；每个角色分别核对组件、调用链、共享、唯一边界、生命周期。未知链只拒绝对应角色|6d9cff83|
|整个模型类不在 model_types 就拒绝全部角色|需要模型调用关系的源码证明，类名本身不能证明或否定复用|改为 model_role_wiring；已有 M1 证据保留，V2-Lite 的 Norm、head/logits 有独立链证明；新增角色未审查不连带已审查角色|6d9cff83 / 0d032383|
|预测器复写三项名单，只有 row18 预测可复用|离线和运行时判断不一致|导入产品同一门槛和生成规则；v2 独立封存，各镜像 V2-Lite 八个变体可进入角色试验|0d032383；预测 8e1b267c0|
|词表、KV head、通信、批共享按 TP2/已验证范围限制|实际依赖是分片、复制、组成员和请求行|任意 N 为未验证候选；enable 前收齐全部 TP 成员分片，检查词表覆盖、KV head 覆盖及复制、实际通信组、批容量。缺 rank、缺站点或不一致拒绝|6d9cff83|

CPU：独立已提交快照 942 项，0 失败、0 错误，4 项留给镜像环境；2/4/8 个非连续 rank、缺 rank、词表缺口/重叠、KV 复制不一致、组错配及“拒绝前不发 enable RPC”有负例。双镜像无设备导入通过，详细数目见候选 identity。

四个 r8f 文件 `reviewed_component_readers.py`、`runner_control.py`、`request_state_reset.py`、`daily_recovery.py` 逐字节保留。候选从已提交版本导出，未混入工作树第二、三批的准备改动。

边界：此批完成源码与无设备验证；新分片接线仍需实机回归。N>2 仅 CPU 模拟，不宣称 TP4/TP8 已实测。多请求账本、全部 Worker 控制通道与 attention 逐层排除属于第二批。Qwen4 w48 发现 CircularBufferSpec 清理适配缺口，单独修复、验证，不能用本批 CPU 结论覆盖。


### w49 反馈

15/17 角色通过；RoPE 与采样噪声被新门槛误拒。原因：多个父 attention 合法共享 rotary 对象，唯一执行边界应为父 forward，而非 rotary 缓存对象；采样器消费聚合概率，词表分片实际属于其 LM-head 生产者。`bde026fd` 修正这两处接线，仍要求父边界唯一、源组件核对和全部 rank 分片覆盖。新候选 `p3-core-scope1-r3-20261211`，清单 `b8744d5b66ad14484b7c440f13e278b54f802e1b69b99d4a594f2c9fe2b51457`，950 项 CPU 及双镜像无设备检查通过；实机补测尚未完成。没有改写已冻结 v2 预测。

w53 已启动同修复候选的 RoPE 和采样两项实机复测，启动前 /home 可用 108,317,827,072 字节；窗口结果另记，不覆盖 w49 失败。

w53 无注入。Docker journal 显示 18:16:39 外部通过容器 ID 发起 stop?t=15；18:16:40 工具才记录连接拒绝；18:16:41 本任务按名称 stop?t=30 时容器已经停止。非 OOM，退出码 0。现有日志不能认定调用者身份。两个修复项仍待补测，已询问是否有并行清理任务；此窗不计产品失败或通过。详见 `p3-w53-interruption-20261211.json`。

### w54 / w55 实测更新

w54 在 bde026fd 候选上完成 RoPE、采样噪声两项，2/2 通过；同进程恢复、全 rank 审计和最终 readiness 通过，未重建。窗口 391.279 秒，已撤销隔离，原件与独立审查已归档。RoPE 本题回答未变；采样回答由 The sky appears blue 变为 The sky looks blue，未评分正确性，不能据此断言退化。w49 原有失败记录保留。

w55 是 v2 冻结预测之后 V2-Lite 首项实测，Norm 没有通过：input_layernorm 的真实 MLA 不透明消费未记录，post_attention_layernorm 已有消费；原位重置因 AscendMLAAttentionSpec 未审查而拒绝。蓝区重建成功，窗口关闭并撤销隔离；重建不能算同进程恢复。v2 预测原件保持不变，这两项列为预测与运行时差异。

281dcbe7 增加独立 dense MLA 输入读取与状态重置适配，旧四个 r8f 文件不改；仅接线 runtime 的 reader 分派和 state_reset_dispatch。20 项定向 CPU 测试通过，全量和实机仍待完成。
