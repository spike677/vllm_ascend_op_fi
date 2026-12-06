# B8 基线请求关联修正

w24 的 `quant.batch_scale_crowding` 在 baseline/4 取证时报告 `B3_BATCH_ACTUAL_SUBREQUEST_ID_SET`，尚未 inject。八题均正常返回，双 rank 审计归零，队列继续执行 8K 和通信。

实际安装的 0.26 有两步 ID 构造：completion 层按 choice index 建立子请求；`vllm/v1/engine/input_processor.py` 第240行再追加 `-{random_uuid():.8}`。后者源码 SHA256 为 `c5673988c0f7cfec268220e3f044e718702c015a4f236c020937cfd40a793f15`。原执行器只绑定 completion 源码 SHA，误把不带后缀的 ID 当成最终 Worker ID。

修正仅在新增测试工具 `batch_request_ids.py`、`batch_v026.py`：验证实际 input_processor 源码 SHA；从两个 rank 的真实取证键读取完整 ID；以本次请求基名、0–7题号和8位十六进制后缀严格关联。缺题、重复题号、其他请求、额外题号或双 rank 映射不一致均拒绝。完整 ID 原样用于后续 scheduler frame 关联，不修改原件中的 ID，不凭字典顺序分配题号。

其余 B8 请求、完整 logits 比较、帧消费、恢复及审计检查沿用冻结执行器。原 c22 产品93文件、wheel、Native 不变。w24 的工具副本不热改；w25 使用带SHA的新工具重跑 B8 完整回归和日常 CFE 检查。工具修正第1次，产品修正0次。

验证：3项 ID 正负例通过；w24 真实失败原件已离线恢复八题的双 rank 映射；124 无设备预检15项通过。A2 重跑结果另见 w25 记录，不以CPU结果代替。
