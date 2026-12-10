# W8A8 统一组件选择：首次实际接线

当前状态：CPU 通过，尚未在 NPU 验证。当前 P2 的 daily-r1 wheel 不变。

## 实际调用路径

`quant.install` 保留既有 `validated_sites` 的来源、量化方法、布局与 Prepared 声明检查，随后对全部位置调用 `quant_component.select`。统一的 `select_candidate` 只有一个无缺项候选时才返回组件；所有位置选择完成后才安装 apply 包装。

所选 `W8A8Component` 持有实际 apply 的执行包装、每次操作的 owner/generation、真实读取回执及 clean 生命周期。Tensor 和 Prepared 两条路径复用原来的 `QuantMode`、`DailyQuantMode`、`apply_prepared`；没有重新计算一套量化数学。真实 QMM 返回后才记录操作数消费；输出重重量化及输入衰减的消费仍由原 `Consumption` 的真实读者回调记录，复制不计为消费。

`Runtime.clean` 在排空后检查所选组件无在途调用且 owner/generation 相同，执行原恢复流程后才将同一组件置为已清理。状态回包的 `quant_components` 记录选择依据、执行数、真实读取数、最后读者和 clean 回执。它不授予资格，也不把调用次数当成恢复证明。

选择依据包括：已审 W8A8 方法和 apply、未分块、真实 INT8 权重及 scale 存储、原源码守卫结果、Prepared 声明。CPU 明确记为 fixture，不能充当现场源码证明。动态 DQ/QMM 配对及真实消费仍在每次执行检查；安装时不会把这些动态事实预填为通过。

当前只接一个既有 W8A8 实现。FIA、ND/NZ 仍是已有独立实现；它们的统一选择尚未接通。家族档案和第二实现验收也仍是 P3 后续工作。

## 变更范围

| 文件 | 改动 |
|---|---|
| fault_injection/b3/quant_component.py | 新增选择结果持有的执行、消费、clean 薄包装 |
| fault_injection/b3/quant.py | 安装经选择器创建的包装；真实 QMM 消费通知同一组件 |
| fault_injection/b3/consumer_aliases.py | 仅已安装量化组件的活动量化配方通知延迟消费，其他配方不变 |
| fault_injection/b3/runtime.py | clean 前后调用组件；status 输出选择与生命周期证据 |

原语、配方、Native 和当前 P2 候选没有修改。测试夹具补实际 rank/weight_scale；离线测试通过环境变量定位已封存原件，不修改原件或生成的源码契约。

## 验证

`p3-components-cpu-20261210.json`：799 项，795 通过，4 项 serving 依赖跳过，失败和错误均为 0。专项包含 Tensor/Prepared 真实算子、全部既有量化 handler、延迟消费、原输入不变、随机状态不变、选择器拒绝确实阻止安装、缺 INT8/scale、歧义、其他配方不受影响、原函数异常不重放、跨 owner clean 拒绝、真实 Runtime.clean。

首次全套测试暴露了通知函数对无量化组件 CPU 路径的属性依赖、一个旧夹具缺 rank/实际 scale 名称、两份离线原件目录未定位。首次日志及回执保留在 `.codex-tmp/p3-components-cpu-first-failure.*`。修复并复跑后得到上述结果，没有删用例或放宽判据。

下一步：完成无设备镜像检查，然后用独立候选在 Qwen3.8 比较 P2 的同一请求、顺序、seed、故障和恢复完整 logits、计数及审计。未完成前只能说 CPU 接线通过，不能说 P2 的 NPU 结果已保持一致。

## 独立候选无设备检查

候选 p3-components-r1-20261210：513 个源码/测试文件，CPU 802 项（798 通过、4 项依赖服务镜像而跳过）；0.26 与 Qwen4 镜像各 17/17 通过、0 跳过，全部产品模块从安装目录加载并逐文件核对 SHA。详见 [安装回执](p3-components-installed-20261210.json)。本轮未占 NPU；当前 P2 仍使用 daily-r1。候选还含此前已批准的可选测量接线，不能称为只有 Quantization 四文件变更；NPU 对照前必须出相对 daily-r1 的完整变更清单。
