# r4离线样张（待确认）

这不是已安装的r4输出。所有数字由原件直接派生；合成失败场景单独标注，不算NPU证据。JSON_FILE沿用原运行路径，当前副本位置和SHA见sample-index.json。

[规范](../cli-output-style.md) · [49项说明表](descriptions.md) · [逐项统计事实](facts.json) · [来源与SHA](sample-index.json)

## 需要一起确认的口径

- 保留JSON_FILE机器尾行；长绝对路径不截断，单独豁免100列。
- row7说明改为投影输入幅值扰动，不把增益说成token贡献置零。
- row14的query快照为1.79MiB，不能拿clean的3.57MiB替换。
- 公共18的方差档对应库行30；reuse不称为原机理。

## 样张

### samples/r3-row14-show.txt — REAL_ORIGINAL

```text
[OK] 可用  external.row14_int8_token_post  3.0 秒
  作用:         以逐token尺度对写入K缓存的值做INT8量化变换。 复用能力；KV量化变体
  登记目标:     16 个（非命中）/ 16 层（3–63，间隔4）/ 库行 14
  模块:         self_attn.attn 16
  本部署:       正式登记 / Ascend910B4 / 0.26.0+empty / 9.1.0 / text_1024_tokens4 / TP2
  已验证范围:   上下文 1024 / 生成 4 token / 1 序列
  服务容量:     上下文 8192 / 生成 8190 token / 1 序列；当前请求是否超范围未提供
  效果/限制:    NLL/PPL或回答；以实际证据为准；使用旋转后尺度；仅全注意力层、按页代际恢复
  下一步:       dcat "inject external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103106-show-zfcljr_g.json
```

### samples/r3-row14-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.row14_int8_token_post  50.5 秒
  会话:         owner worker-group-6dbf28a7... / 代际 1
  请求:         等待符合条件的请求；尚无业务命中证据
  范围:         已验证范围见show；服务容量不代表已验收范围
  提示:         先发送推理请求，再查询调用；用完clean
  下一步:       dcat "query external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103125-enable-r8023avm.json
```

### samples/r3-row14-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.row14_int8_token_post  0.2 秒
  会话:         owner worker-group-6dbf28a7... / 代际 1
  请求来源:     业务 1 / 测量 8 / 金丝雀 2（分别计数）
  rank0 调用:   施加 656 / 改变 656 / 失败 0
  rank1 调用:   施加 656 / 改变 656 / 失败 0
  合计调用:     施加 1,312 / 改变 1,312 / 失败 0（跨rank，非请求数）
  最近请求:     ID/调用数未提供；仅有序号 9
  快照:         rank0 1.79 MiB / 16 MiB (11.17%)
  快照:         rank1 1.79 MiB / 16 MiB (11.17%)
  元素级统计:   本版未提供；数值效果见dcatpfi-effect report
  下一步:       dcat "clean external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103412-status-son_s521.json
```

### samples/r3-row14-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  external.row14_int8_token_post  29.2 秒
  恢复:         字节 已恢复 / 金丝雀 一致
  审计:         rank0、rank1资源为0；可以继续服务
  rank0 调用:   施加 656 / 改变 656 / 失败 0
  rank1 调用:   施加 656 / 改变 656 / 失败 0
  合计调用:     施加 1,312 / 改变 1,312 / 失败 0（跨rank，非请求数）
  下一步:       dcat "show external.row14_int8_token_post"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103412-disable-0unphzde.json
```

### samples/r3-row14-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 可用  external.row14_int8_token_post  15.0 秒
  ΔNLL / PPL:   -0.0801225 / 0.923003（6位有效数字）
  非有限logits: 0 个（rank局部logits合计，非注入元素数）
  测量题数:     4 题 / 与故障请求总数分开统计
  回答:         文本相同；短输出有截断，不能判定完整回答正确性
  解释:         负ΔNLL仅称变化，不称退化；本报告不新增资格
  证据:         measurement-control/0002.json
  证据SHA256:   142cb865fe7c71ecab48401fa0443ae66488b1a4b6a243e56b792a8c2ae1580d
  下一步:       dcat "query external.row14_int8_token_post"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/r3-row18-show.txt — REAL_ORIGINAL

```text
[OK] 可用  18.variance_under4  2.8 秒
  作用:         按方差偏小4倍对应的固定增益放大归一化输出。 现象代理
  登记目标:     161 个（非命中）/ 64 层（0–63）/ 库行 30
  模块:         input_layernorm 64 · post_attention_layernorm 64 · self_attn.fused.k_norm 16
                self_attn.fused.q_norm 16
  非层目标:     language_model.model.norm
  本部署:       正式登记 / Ascend910B4 / 0.26.0+empty / 9.1.0 / text_1024_tokens4 / TP2
  已验证范围:   上下文 1024 / 生成 4 token / 1 序列
  服务容量:     上下文 8192 / 生成 8190 token / 1 序列；当前请求是否超范围未提供
  效果/限制:    NLL/PPL或回答；以实际证据为准；不实现训练方差错误；对应故障库行30
  下一步:       dcat "inject 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103459-show-ou0x9cav.json
```

### samples/r3-row18-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  18.variance_under4  59.1 秒
  会话:         owner worker-group-404ed481... / 代际 1
  请求:         等待符合条件的请求；尚无业务命中证据
  范围:         已验证范围见show；服务容量不代表已验收范围
  提示:         先发送推理请求，再查询调用；用完clean
  下一步:       dcat "query 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103518-enable-0a94q6ly.json
```

### samples/r3-row18-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  18.variance_under4  0.2 秒
  会话:         owner worker-group-404ed481... / 代际 1
  请求来源:     业务 1 / 测量 8 / 金丝雀 2（分别计数）
  rank0 调用:   施加 9,177 / 改变 9,177 / 失败 0
  rank1 调用:   施加 9,177 / 改变 9,177 / 失败 0
  合计调用:     施加 18,354 / 改变 18,354 / 失败 0（跨rank，非请求数）
  最近请求:     cmpl-844d05ba82b56a7f-0-85c3233c / 施加 1,288 次
  元素级统计:   本版未提供；数值效果见dcatpfi-effect report
  下一步:       dcat "clean 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103730-status-nv5ks79g.json
```

### samples/r3-row18-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  18.variance_under4  29.8 秒
  恢复:         字节 已恢复 / 金丝雀 一致
  审计:         rank0、rank1资源为0；可以继续服务
  rank0 调用:   施加 9,177 / 改变 9,177 / 失败 0
  rank1 调用:   施加 9,177 / 改变 9,177 / 失败 0
  合计调用:     施加 18,354 / 改变 18,354 / 失败 0（跨rank，非请求数）
  下一步:       dcat "show 18.variance_under4"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103730-disable-tb3k4p4g.json
```

### samples/r3-row18-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 可用  18.variance_under4  14.6 秒
  ΔNLL / PPL:   10.0419 / 22970.1（6位有效数字）
  非有限logits: 0 个（rank局部logits合计，非注入元素数）
  测量题数:     4 题 / 与故障请求总数分开统计
  回答:         有变化；短输出有截断，不能判定完整回答正确性
  解释:         负ΔNLL仅称变化，不称退化；本报告不新增资格
  证据:         measurement-control/0003.json
  证据SHA256:   c76a448e75b0ead48b2567d29761b5795c05531367f06df2162cbab58342669e
  下一步:       dcat "query 18.variance_under4"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/r3-row7-show.txt — REAL_ORIGINAL

```text
[OK] 可用  external.module_input_gain  2.8 秒
  作用:         改变投影模块输入幅值，观察下游量化与推理变化。 现象代理
  登记目标:     304 个（非命中）/ 64 层（0–63）/ 库行 7
  模块:         mlp.down_proj 64 · mlp.gate_up_proj 64 · linear_attn.in_proj_ba 48
                linear_attn.in_proj_qkvz 48 · linear_attn.out_proj 48 · 其他 32
  本部署:       正式登记 / Ascend910B4 / 0.26.0+empty / 9.1.0 / text_1024_tokens4 / TP2
  已验证范围:   上下文 1024 / 生成 4 token / 1 序列
  服务容量:     上下文 8192 / 生成 8190 token / 1 序列；当前请求是否超范围未提供
  效果/限制:    NLL/PPL或回答；以实际证据为准；不是token贡献置零，也不复现MoE超容量根因
  下一步:       dcat "inject external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102653-show-352xnoqx.json
```

### samples/r3-row7-inject.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.module_input_gain  54.9 秒
  会话:         owner worker-group-6bf9d8a5... / 代际 1
  请求:         等待符合条件的请求；尚无业务命中证据
  范围:         已验证范围见show；服务容量不代表已验收范围
  提示:         先发送推理请求，再查询调用；用完clean
  下一步:       dcat "query external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102712-enable-fahda8no.json
```

### samples/r3-row7-query.txt — REAL_ORIGINAL

```text
[OK] 已开启  external.module_input_gain  0.2 秒
  会话:         owner worker-group-6bf9d8a5... / 代际 1
  请求来源:     业务 1 / 测量 8 / 金丝雀 2（分别计数）
  rank0 调用:   施加 12,464 / 改变 12,464 / 失败 0
  rank1 调用:   施加 12,464 / 改变 12,464 / 失败 0
  合计调用:     施加 24,928 / 改变 24,928 / 失败 0（跨rank，非请求数）
  最近请求:     cmpl-b43d0344512438b4-0-be4203c0 / 施加 2,432 次
  元素级统计:   本版未提供；数值效果见dcatpfi-effect report
  下一步:       dcat "clean external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103022-status-j7wsik20.json
```

### samples/r3-row7-clean.txt — REAL_ORIGINAL

```text
[OK] 已关闭  external.module_input_gain  26.9 秒
  恢复:         字节 已恢复 / 金丝雀 一致
  审计:         rank0、rank1资源为0；可以继续服务
  rank0 调用:   施加 12,464 / 改变 12,464 / 失败 0
  rank1 调用:   施加 12,464 / 改变 12,464 / 失败 0
  合计调用:     施加 24,928 / 改变 24,928 / 失败 0（跨rank，非请求数）
  下一步:       dcat "show external.module_input_gain"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-103022-disable-2mwy_wf0.json
```

### samples/r3-row7-measurement-report.txt — REAL_ORIGINAL

```text
[OK] 可用  external.module_input_gain  14.5 秒
  ΔNLL / PPL:   0.0286242 / 1.02904（6位有效数字）
  非有限logits: 0 个（rank局部logits合计，非注入元素数）
  测量题数:     4 题 / 与故障请求总数分开统计
  回答:         有变化；短输出有截断，不能判定完整回答正确性
  解释:         负ΔNLL仅称变化，不称退化；本报告不新增资格
  证据:         measurement-control/0001.json
  证据SHA256:   bddb7acd5ed7706e3e8cc3d8975f4c851616b5c992259721c59c40a701e719fd
  下一步:       dcat "query external.module_input_gain"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/r3-list.txt — REAL_ORIGINAL

```text
[OK] 可用  当前部署能力  耗时未提供
  部署:         07a319a5366f4683939c46a8a937d53e
  概览:         text_1024_tokens4 / 可用 3 / 受限 0
  状态    机制                                         库行
  可用    external.module_input_gain                   7
  可用    18.variance_under4                           30
  可用    external.row14_int8_token_post               14
  下一步:       dcat "show <机制名>"
JSON_FILE=/root/.local/state/dcatpfi/operations/20261204-102645-list-k7bq1uef.json
```

### samples/r3-startup.txt — REAL_ORIGINAL

```text
[OK] 可用  服务就绪（历史原件）  耗时未提供
  API:          已就绪（host.log）
  故障控制:     已就绪（host.log）
  profile:      text_1024_tokens4
  已响应rank:   0、1
  可用机制:     3 个（各机制rank原件见详情）
  日志:         /home/dcat-q38-full-20261201/r3-text3-1796379723187166714/service/vllm-host.log
  下一步:       dcat "list fault"
JSON_FILE=/home/dcat-q38-full-20261201/r3-text3-1796379723187166714/service/ready.json
```

### samples/r3-inject-stderr.txt — REAL_PROGRESS_LOG

```text
[进行中] 开启中，已等待 0 秒
[进行中] 开启中，已等待 5 秒
[阶段] 检查可用能力
[阶段] 选择已登记配置
[阶段] 检查可用能力
[进行中] 开启中，已等待 10 秒
[阶段] 执行金丝雀校验请求
[进行中] 开启中，已等待 15 秒
[阶段] 检查可用能力
[阶段] 准备本次注入
[进行中] 开启中，已等待 20 秒
[阶段] 检查可用能力
[进行中] 开启中，已等待 25 秒
[阶段] 准备本次注入
[进行中] 开启中，已等待 30 秒
[进行中] 开启中，已等待 35 秒
[进行中] 开启中，已等待 40 秒
[进行中] 开启中，已等待 45 秒
[阶段] 开启故障
[进行中] 开启中，已等待 50 秒
```

### samples/r3-clean-stderr.txt — REAL_PROGRESS_LOG

```text
[进行中] 清除中，已等待 0 秒
[进行中] 清除中，已等待 5 秒
[阶段] 关闭与恢复校验
[进行中] 清除中，已等待 10 秒
[进行中] 清除中，已等待 15 秒
[阶段] 解除绑定
[进行中] 清除中，已等待 20 秒
[进行中] 清除中，已等待 25 秒
```

### samples/fixture-missing-rank.txt — SYNTHETIC_LAYOUT_ONLY: 删除rank1 counters并标UNKNOWN

```text
[UNKNOWN] 状态未知  external.row14_int8_token_post  耗时未提供
  原因:         rank计数或合计缺失/不一致
  请求来源:     业务 1 / 测量 8 / 金丝雀 2（分别计数）
  rank0 调用:   施加 656 / 改变 656 / 失败 0
  rank1 调用:   状态未知；不按0次计
  合计调用:     状态未知；不以已知rank代替全组
  最近请求:     ID/调用数未提供；仅有序号 9
  快照:         rank0 1.79 MiB / 16 MiB (11.17%)
  快照:         rank1 1.79 MiB / 16 MiB (11.17%)
  元素级统计:   本版未提供；数值效果见dcatpfi-effect report
  下一步:       dcat "query external.row14_int8_token_post"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/fixture-recovery-unproven.txt — SYNTHETIC_LAYOUT_ONLY: 将字节恢复证明改为缺失

```text
[FAIL] 恢复未证实  external.row14_int8_token_post  耗时未提供
  恢复:         字节 未证实 / 金丝雀 一致
  审计:         恢复证明不完整；暂停新流量，保留审计原件
  rank0 调用:   施加 656 / 改变 656 / 失败 0
  rank1 调用:   施加 656 / 改变 656 / 失败 0
  合计调用:     施加 1,312 / 改变 1,312 / 失败 0（跨rank，非请求数）
  下一步:       dcat "query external.row14_int8_token_post"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/fixture-snapshot-warning.txt — SYNTHETIC_LAYOUT_ONLY: 把rank0快照设为上限75%，warning为是

```text
[OK] 已开启  external.row14_int8_token_post  耗时未提供
  会话:         owner worker-group-6dbf28a7... / 代际 1
  请求来源:     业务 1 / 测量 8 / 金丝雀 2（分别计数）
  rank0 调用:   施加 656 / 改变 656 / 失败 0
  rank1 调用:   施加 656 / 改变 656 / 失败 0
  合计调用:     施加 1,312 / 改变 1,312 / 失败 0（跨rank，非请求数）
  最近请求:     ID/调用数未提供；仅有序号 9
  警告快照:     rank0 12.00 MiB / 16 MiB (75.00%)；先clean
  警告快照:     rank1 1.79 MiB / 16 MiB (11.17%)；先clean
  元素级统计:   本版未提供；数值效果见dcatpfi-effect report
  下一步:       dcat "clean external.row14_int8_token_post"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/fixture-refused.txt — SYNTHETIC_LAYOUT_ONLY

```text
[FAIL] 被拒绝  external.row14_int8_token_post  耗时未提供
  原因:         PRODUCT_ATTACHMENT_CONTRACT_REJECTED
  影响:         状态改动/服务可用性未提供，不能推断无写入
  处理:         保留原件；核对服务状态和审计，勿自动重试注入
  下一步:       dcat "query fault"
  详情:       原件未提供机器路径；见样张来源索引
```

### samples/real-service-missing.txt — REAL_ORIGINAL_FIELDS_ONLY

```text
[UNKNOWN] 状态未知  当前部署  耗时未提供
  原因:         SERVICE_INDEX_FILE_MISSING
  影响:         状态改动/服务可用性未提供，不能推断无写入
  处理:         保留原件；核对服务状态和审计，勿自动重试注入
  下一步:       dcat "query fault"
  详情:       原件未提供机器路径；见样张来源索引
```

## 验证边界

原件回放只验证显示字段与版式，不代表产品渲染层已接入，也不替代未来A2验证。实机窗口待样张批准后启动。旧包、黄区LATEST和截图冻结文件未改。
