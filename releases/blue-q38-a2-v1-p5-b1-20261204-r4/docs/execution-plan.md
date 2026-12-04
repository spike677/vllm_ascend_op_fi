# r4 执行与 B.2 身份结论

以 r3 发行提交 ef7cf401 为基线。r4 不改 Worker、机制、Native 或测量数学实现；保护源码及 wheel 内字节均核对。定向 CPU 已通过 34 项，随后原件回放、完整 CPU、安装检查，再用同一候选身份实跑 7（MLP）、14、30（under4）、40。每个 A2 窗口不超过 115 分钟，开始前 /home 至少剩余 15 GiB，关闭后撤销卡 2/5 隔离并保留原件。

第 7 行使用 external.mlp_output_rows，与旧 input_gain 是不同机制，不要求两者的效果相等。14、30、40 对照 r3 的相同机制、相同参数原件；第 7 行独立核对真实效果及同窗口的精确恢复。四项均需双 rank 计数、消费者、字节恢复、资源归零、基线/恢复 hidden 和 logits 逐位证明。

今晚不启动截图服务；发布后继续并发对照和B.2验证。截图必须等负责人确认。其余 profile 按用户截图顺序切换。黄区继续 r2 的 T0–T7，不因蓝区 r4 中途切换。截图记录版本 r4，推理经测试入口转发；B.2 改为直连业务 API。

## B.2 的实现身份

product_host.py、persistent_product_host.py、product_observer.py 都在 L3 实现身份内。依据：dcatpfi_tools/frozen_identity.py 的 PRODUCT_ROOTS 包含 src，implementation_manifest 枚举其中产品源文件，digest 对完整清单计算；experiments/q38_a2_full_20261201/freeze_candidate.py 直接用该清单生成 implementation_sha256。但安装身份变化不等于自动重跑49项：formal_registration 的 reviewed transition 支持在已审查的行为等价条件下沿用原L3。详见 identity-and-control-package-correction-20261204.md。

因此 B.2 功能验证按共用路径选代表，但发布登记另用新实现身份重跑 49 变体单循环并重新登记，不拆分实现身份，不将 r4 证据冒充新路径验证。

## 时间估计

r4 代码/回放约 2 小时，安装后一个有界 A2 窗口，审查打包约半小时；失败按实际原因修复后更新估计。B.2 CPU 工作与 r4 实机及并发对照并行，共用路径 A2 估计半天，49 项登记单循环另需一个夜间批次。时间为估计，不替代验收门禁。

最新窗口规则：新窗口启动前/home至少10 GiB，单窗口不超过3小时；当前r4的115分钟上限不延长。08:30只汇报，登记不按时间暂停；09:00后由负责人决定截图和卡位切换。
