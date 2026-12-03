# P5-A.1: alias15 新口径登记补充

A2 + vLLM 0.26 + CANN 9.1 + Qwen3.8 W8A8 TP2/eager。49 FORMAL_PASS，0 V1_CLOSED。
产品仍为 R6 原样三 wheel；本包是登记与离线审查增量，不含 R7，不授予正式免许可运行资格。
审查源码提交 441b513a；产品源码 1dcadf472e1dc7b8424eda7f8a16aa008c9b3a0d。

15.alias_detach 的真实三循环（owner A/B/B）及新进程复核通过。故障 hidden/logits 不要求逐位相同；精确 hit、failed=0、消费者、每循环效果、OFF/health 精确恢复及资源清零仍为硬门禁。四次 fault 都有文本变化；首循环 ΔNLL=3.301651424019724；其余未采 forced decode 的 NLL 保留 null。
原48项L3记录与 P5-A 完全相同。黄区审视包仍为 r1.2，到 P5-B 再统一更新。

## 原件与校验
本包含新登记、台账、census、效果、CFE、31个新增内容地址原件和完整独立离线审查模块。
原48项原件继续使用 P5-A 的两份 SHA 固定归档；不重复打包。先按 P5-A 执行 verify_delivery.py 恢复原件。
安装 P5-A 的三个 wheel 后，在本补充目录执行：

```sh
python verify_delta.py --base-registration /path/to/P5-A/registration --review-chains
```

工具先校验本包 manifest，再从 --base-registration 只复制缺少且哈希相符的原件到新目录，最后审查全部49条链。不会修改 P5-A。
独立 reviewer 的优先导入仅用于离线审查；不要把 reviewer 放到推理服务 PYTHONPATH。
registered.cfe 是登记产物；当前 Worker 仍使用验收许可。R7 正式路径由后续独立发行验证。
