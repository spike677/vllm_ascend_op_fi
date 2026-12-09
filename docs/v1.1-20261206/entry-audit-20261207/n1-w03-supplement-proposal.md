# N1第三窗补测审批稿

状态：已由附件 ce2f75b4 单独批准并执行，启动时被上游 QSA backend 拒绝；窗口已关闭，没有发出测试请求。结果和首次错误见 [w03 结果](n1-w03-result-20261209.md)。下文保留获批方案，不代表已完成其中的推理对照。

## 已完成的准备

固定Qwen4镜像无设备依赖检查exit 0，原件SHA核验通过。`HAS_TRITON=true`、`HAS_ASCENDC_BATCH_INVARIANT=true`、FIA workspace查询存在，torch_npu为2.10.0.post7。`batch_invariant.py` SHA256为 `5478d6c7fc75ce25c33cad1e7e276f0eb450fdb5ca48a354f207f311601bec36`。回执见 `n1-determinism-dependency-check.json`；检查没有NPU设备，没有开启开关。

固定源码 `_init_worker_distributed_environment` 调用 `init_batch_invariance()`。上游开关会同时设置weight_nz_mode=0、HCCL严格确定性、LCCL确定性、NPU确定性级别3，并替换部分算子。它是一个开关的完整行为，不把结果归因于其中单个替换。

V2只读套件 `ReadonlyGate` 会持锁执行完整HTTP响应，因此w02的两条HTTP并发实际被串行化，不能检验同批。此次用一个completion请求的 `prompt=[tokens,tokens]`，不移除锁；最终仍以真实prepared rows为准，调度器若拆批就明确记未观察到同批。

## 固定窗口

- 名称w03，容器`dcat-n1-readonly-w03`；原镜像、原Qwen4量化模型、TP2/eager、prefix off、MTP off，max_model_len=8192、max_num_seqs=8、batched tokens=8192，与w02一致。
- 只加 `VLLM_BATCH_INVARIANT=1`，并启用只读的设置调用记录。没有产品wheel、没有inject/clean，不修改上游源码、模型或已存原件。
- 先核对双rank实际setter(3)成功返回、注册对象存在、norm/sum替换对象、NZ/HCCL/LCCL实际值；任何一项缺失即记 `DETERMINISM_SWITCH_NOT_PROVEN_EFFECTIVE`，不声称开关有效。
- 固定23-token历史，串行8次、每次生成1token；然后同一HTTP请求双prompt，两轮，各返回2个choice。记录完整logits、真实请求行/状态槽、QSA边界和初末开关事实；按choice index与实际行关联复核。
- 串行组与w02的相同短请求作开关对照；两轮双prompt作本窗同批重复性对照。不把不同提示长度或不同采集方式混成同一噪声分布。
- 卡2/5的ATK沿用当前授权，有界隔离；/home≥10GiB、最长7200秒，预计15–25分钟（含加载，估计）。首错保留，失败只取证关闭，不修上游；结束撤销隔离，记录服务恢复回执。

## 执行与复核

本地工具准备在 `experiments/v2_readonly_20261209/`：新增n1_determinism.py，n1_probe增加只读事实RPC，run_n1增加w03分支。设置观察器只调用原函数一次，保持参数、返回和首次异常；日志写入失败单列capture_errors，不能覆盖上游首错。CPU用例覆盖这些条件。批准后以新工具目录上传，同镜像无设备预检通过后启动 `python3 <新工具目录>/run_n1.py w03`，不覆盖probe-r2。

独立复核必须验证：原件SHA、每rank输入相同、实际同批行、choice对应、非有限值、完整logits、首token、同轮rank一致、跨轮是否逐位一致、实际开关生效证据及关闭回执。若仍不同，报告波动和最早可见边界，不修改N2阈值迎合结果。

本窗只补N1事实，不批准V3/V4注入、不授L3、不打标签或切LATEST。N2统计门禁继续等待单独审批。
