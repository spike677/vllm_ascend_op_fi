# r2 使用约束（r3 继续适用）

本次只补充说明，不改变产品、wheel、Native 或当前复测。截图使用逐行 manual 文档中的标准 JSON curl，不使用 `Accept: text/plain`，也不使用现有自动演练 demo.sh 作为截图命令。自动演练脚本与原件保留，用于说明本次实际如何测试，不改写旧原件的响应格式。

业务请求只通过测试宿主 Unix socket 转发。宿主在整个业务请求期间持锁，一次只处理一个；独立客户端同时提交会排队，不能称为模型并发。B8 是一次 HTTP 请求包含八个 prompt，内部实际调度可为 1/8/8/8/7，与八个独立客户端并发不同。

除 model/prompt 外，只接受 temperature、seed、max_tokens、logprobs 四个参数；HTTP 层 max_tokens 范围为 1–64。默认 temperature=0、seed=42、max_tokens=4。max_tokens 不超过 4 时仍保留 min_tokens=4、ignore_eos=True；超过 4 才去掉 min_tokens 并设 ignore_eos=False。因此 1–3 存在 min_tokens 大于 max_tokens 的冲突，可能被 vLLM 拒绝（源码判断，本次未新增实机验证）。建议请求值在 4–64 内，同时遵守各机制 capabilities/登记范围；HTTP 接受范围不等于扩大产品资格。32-token 演示仍按研究范围标注，通信使用约定的 16 token。

视觉 profile 固定附带启动时选定、经 SHA 核对的一张图片；r2 不支持通过此入口更换用户图片。缺视觉塔不能用文本实例冒充视觉验收。

持久类及时 clean：按 query 的容量提示执行 clean → audit 归零 → 再 inject。Worker→Host 临时快照仍会增长，不是固定内存；256-token 的历史 row14 场景单 rank 约 8 MB，建议剩余请求数已为 0。不要据此把 r2 的 HTTP 上限改成 256。

长输入、分段 prefill 可能触发请求映射守卫，甚至使引擎退出。夜间范围证据见 boundary-evidence/，配置为已发布 B.1、max_model_len=8192、prefill 预算 1024；它不扩展当前范围。出现 recovery_required 或 readiness 不可用时停止新流量和 inject，保留原件；未证明恢复时不能继续下一项。

截图期间不绕过测试宿主向 vLLM API 发并发请求。此后果尚待截图全部完成后，在独立窗口验证；不能把源码推断写成本次并发实测。验证计划见 post-screenshot-concurrency-plan.md。
