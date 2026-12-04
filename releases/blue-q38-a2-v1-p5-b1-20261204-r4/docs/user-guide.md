# r4 命令与截图

dcat 的 list、show、inject、query、clean 命令格式不变。具名操作成功时最多五行，末行终端为“详情：路径”，脚本输出为 JSON_FILE=路径。完整结果只执行一次并保存。query 显示本次开启时长及业务请求数；没有逐请求来源关联的算子次数不显示。异常 rank 才逐行列出。

效果报告显示机制标题、基线/故障/变化三列及原 4 题回答是否变化。有限值、非有限值和无法计算的结果按原件显示；空值不写成零。

```sh
dcat "show external.mlp_output_rows"
dcat "inject external.mlp_output_rows"
curl --unix-socket /run/dcatpfi/current/inference.sock -H 'Content-Type: application/json' --data '{"model":"acceptance","prompt":"Sort 3, 1, 2 in ascending order. Reply with only the numbers.","max_tokens":32,"temperature":0,"seed":42}' http://localhost/v1/completions
dcat "query external.mlp_output_rows"
dcat "clean external.mlp_output_rows"
```

上述推理经 r4 测试入口转发；max_tokens 为 1–3 时不再沿用 min_tokens=4。B.2 发布后推理改为 http://127.0.0.1:18947，启动也不再创建 inference.sock。dcat 五命令、baseline/measure/report、状态词及 JSON_FILE 契约保持。

截图主项：7 是 MLP 输出置零；18 是 api_half；30 是方差档。28 的 denominator_replay 尚未实现，不以 35 的 query_partition_proxy 充数；39mr 是有限精度现象代理；6 是真实位置阈值；41 按后续 D032 的 tail_column 决定，旧 original 摘要不作为实现原文。覆盖性质只写进报告，不进入命令回显。

本版仍执行自动恢复校验，耗时行为与 r3 相同。只在快照接近上限时提示处理。黄区此时继续 r2，B.2 再迁移套件读取 JSON_FILE。
