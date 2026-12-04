# 视觉 9 项 r2 实测总结

实际视觉 profile，两个 rank；不是文本实例上的 Conv3d 静态身份。9 项都完成真实注入、效果、clean 和审计。短回答均未改变，NLL/PPL 出现数值偏差。

| 机制 | ΔNLL | PPL 比值 | 非有限值 |
|---|---:|---:|---:|
| 20.operator_input_precision_transform | 0.018968056511585327 | 1.019149092920197 | 0 |
| 20.operator_input_precision_transform.bits2 | 0.16100458707430787 | 1.1746903571934704 | 0 |
| 20.operator_input_precision_transform.bits4 | 0.006430583776193753 | 1.006451304371408 | 0 |
| 20.operator_input_precision_transform.to_fp16 | 0.04248735382765702 | 1.0434028612378379 | 0 |
| external.conv3d_internal_recompute | 0.04248735382765702 | 1.0434028612378379 | 0 |
| external.conv3d_output_gain | 0.18534223191035923 | 1.203630290343163 | 0 |
| external.conv3d_compute_downcast | 0.04248735382765702 | 1.0434028612378379 | 0 |
| 17.spatial_padding | 0.3736204507051164 | 1.4529855661396505 | 0 |
| 32.conv3d_input_e4m3range_fakequant | 0.15945666752266704 | 1.1728734376079084 | 0 |

完整计数、恢复与原件 SHA：[visual-a2-review.json](visual-a2-review.json)。

关停时 vLLM/Python resource_tracker 打印了 semaphore/shared_memory 清理警告，原日志保留。产品审计 leases/owners/bindings/wrappers 为零；不将其扩展为操作系统无任何警告的结论。
