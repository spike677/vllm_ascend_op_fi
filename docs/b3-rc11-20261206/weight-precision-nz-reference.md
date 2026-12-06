# weight.precision 验收参考的 NZ 布局修正

a11 的 q0 inject 在两个 rank 上写入前拒绝，错误为 B3_SEMANTIC_NORMALIZED_4_ULP。没有参数写入，标准收尾后双 rank 审计归零。full-c23-r1 不满足全部 65 项 L3，不发布，不把当前已通过项迁移成新身份的资格。

真实输入来自只读模型的 model.language_model.layers.3.self_attn.o_proj.weight，磁盘形状 [5120,6144]；每 rank 取 3072 列后转置，实际目标为 [3072,5120] INT8。先前独立进程默认 allow_internal_format=False，因此虽然请求格式 29，clone/转换仍可能使用基础格式，不能代表 Worker。安装源码 model_runner_v1.py:224 明确设置 allow_internal_format=True。

在同一镜像、同一 CANN、同一双 rank 权重上启用该设置后，ND 两 rank 均通过，实际 NZ 格式两 rank 均复现原守卫。NZ INT8 直接转浮点后的归一化值与逻辑输入不对应，误差不是几个 ULP 的舍入边界。先将私有参考输入显式转换为 ND 后，原 scale 2 ULP / normalized 4 ULP / 离散一级边界 / INT8 最终舍入检查全部通过，参考结果与未改动的日常计算逐位相同。

原件位于 a11/weight-precision-synthetic、weight-precision-actual、weight-precision-actual-r2、weight-precision-actual-r3、weight-precision-layout-proof。初次实际格式试验因 python -I 屏蔽 CANN 的 TBE 导入路径而中断，保留失败日志；其后用原环境的 python -P 复放。所有模型数据只读，诊断结果仅保存摘要、SHA 和有限差异值，不导出完整权重。

最小修正只在 fault_injection/b3/weight_trace.py 的 generic.weight.precision 验收参考分支：把原权重转换为 ND 私有参考输入，再调用原 precision_reference。参数对象不改，日常 generic.transform、故障数学、尺度、名称、Native 和所有误差门限不改。新增两个 CPU 用例核对参考不修改参数，以及错误参考仍在写入前拒绝。

full-c23-r2 保持 111 个清单文件，只有 weight_trace.py 和 test_weight_trace.py 相比 r1 改变；CPU 191/191 通过。源码清单为 0f8fa3d93359ae79ea54a8f540f63dd8cedc93b2605297c76e9e5cfeb5cb748c。构建完成不代表实机验收完成：接下来完成无设备独立安装、新身份日常逐位对照及全 65 项 L3。c22 截图基线和 LATEST 不动。
