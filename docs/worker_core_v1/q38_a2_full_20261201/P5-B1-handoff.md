# P5-B.1 交接与演示边界

本说明随验证记录发布。未生成 B1 正式审查记录和发行索引前，不表示已经交付。

参考宿主接线与限制见 `b1-reference-host.md`：普通机制按 cursor 增量落盘，query/clean 小于256 KiB，持久类 clean 不先 query。持久 Worker 到宿主的临时快照仍随请求增长，不能称为端到端内存固定；五类增长与建议关闭阈值见 `reports/independent-review.json` 的 reference_host 字段。v1.1 再补持久 cursor。

使用 `reference-host/` 和 `host-entry/` 的桥接，并设置 `DCAT_REFERENCE_HOST` 指向该目录。原三个产品 wheel 与可选测量 wheel 身份不变；仅安装 wheel 而未接入参考宿主，不能获得本次回包和 clean 改善。

这里的“wheel身份不变”是相对已经冻结的B.1候选源码`f326802771fc6733a5c2fbad178f42e799a63dfa`，不是声称B.1全部文件与P5-B相同。B.1的未验证环境与前端工作此前已改动13个准入/宿主/前端文件，671个产品文件不变；逐文件SHA与影响见`reports/b1-shared-byte-comparison.json`和`b1-impact-review.json`。本次参考宿主不再修改这些产品文件，故障机制和Native库不变。

## 安装与入口

安装同包三个产品 wheel；测量需求另装 dcatpfi-effect wheel。不得混用开发源码。
从解压目录先执行 `sha256sum -c SHA256SUMS`。使用独立环境并强制重装同包 wheel，不能仅按版本号判断已安装：

```sh
python -m pip install --no-index --no-deps --force-reinstall candidate/wheels/*.whl optional/*.whl
```

运行库身份以清单、安装字节和源码提交为准；可选测量包的加入不替代三个产品 wheel 的校验。
完整实测原件在evidence/originals.tar.gz，字节SHA见collection.json；避免把大型逐站点JSON重复放进Git。独立verify_delivery.py先核对归档SHA，再安全解压并审查原件。手工审查可在新目录执行tar -xzf，不能只看压缩包里的摘要。
蓝区在宿主同一路径放置模拟旧版 dcat 的入口；正常路径的输出由 dcatpfi-registry 产生，与黄区补丁后二进制相同；负例提示文字已按黄区原文对齐。黄区合入后使用补丁后的旧版二进制（SHA256 8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8），命令和路径相同。

固定入口 `/opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat/dcat`，同目录 `cfe.cnf`。不替换 `/usr/local/bin/dcat`。宿主 PATH 中的 dcatpfi-registry 包装脚本通过 `${DCATPFI_VENV:-/opt/dcatpfi/venv312}` 选择 Python 环境，并访问容器服务的可信 Unix socket。

六条黄区原文对照采用同版本 acceptance.cfe / acceptance-l3.json，不设置 DCAT_SOCKET；新版本的服务范围警告保留，不能为模仿旧输出而删除。

## 正式与未验证环境

保留 P5-B 精确组合资格。环境不匹配时，只有通过已审查目标源码/方法绑定/接口签名、TP/eager和 Native ABI 守卫的组合可显示 UNVERIFIED_ENVIRONMENT；qualification=false，不登记为通过。目标源码变化、未知机制、缺少审查、Native ABI 不匹配仍拒绝。

A2 上的 910B3 预期登记仅为测试夹具，实际硬件仍如实读取为910B4。它不属于可安装的正式登记，不能作为黄区资格。49项0.26/0.30预判只是预判；B.1 不宣称已在黄区或V4运行。

## 演示和测量

当前金丝雀行为：每次 inject 前发送金丝雀建立基线，最多6次，连续结果稳定后才开启；clean 的恢复流程再发一次新金丝雀逐位比对。持久类在金丝雀期间暂停正常请求入口，本参考宿主把同时到达的用户请求排队，因此首 token 延迟可能增加；金丝雀本身不改写用户请求或混入用户回答，实际开启期间的故障效果另计。金丝雀请求会出现在服务端日志和指标中。

和 msprobe 等采集工具一起使用时，采集由用户脚本单独开关，与 dcat 相互独立。顺序为：先 inject，完成后再开启采集；采集结束先停采集，再 clean；采集期间不执行 inject 或 clean。msprobe 和本次参考宿主故障注入同时使用尚未验证，不能把历史采集结果当成本包组合资格。

服务 TP2/eager，max_model_len=8192、max_num_seqs=1、max_num_batched_tokens=8192。三行演示：18.variance_under4（检查真实异常文本）、external.row14_int8_token_post、external.module_input_gain。准入正常/未验证两模式冒烟仍各跑18.api_half、row14。

同一推理服务按机制提供独立产品 socket：product-18.sock、product-18-under4.sock、product-14.sock、product-7.sock。它们共享互斥锁和活动故障检查，不能跨 socket 并发开启。开启前以 ready.json 的实际路径为准，不手工拼接旧进程路径。

最终参考宿主的 status/disable 使用固定控制视图：每 rank 八项累计计数、最近32个请求、首次失败、资格及恢复状态；逐请求逐站点明细分 rank 落盘，完整记录和分段分别记 SHA。product-calls.jsonl 只记录前端控制调用，不再重复攒全量证据。clean 独立执行并返回归档 SHA。控制回包上限256 KiB；独立证据命令分页读取原件。不能把明细不在 query 中显示解释为没有发生事件。持久快照的限制和70%提示见参考宿主说明。

测量端的控制trace也单独保存在measurement-control目录，报告中的control_evidence给出相对路径、字节数和SHA。record（包含逐位置统计、引用token、原件指纹）与summary不投影、不重算，直接透传原工具对象。此处理避免重复的控制证据超过测量接口32 MiB上限；四个wheel和数值算法均不变。完整控制trace包含测量身份、各阶段与清理结果，独立审查校验原件SHA、owner、mechanism及清理结论。

每行顺序：list/show → 标准API基线32token → effect baseline → dcat inject → 标准API故障32token → effect measure → query → clean → health32token → effect report → audit=0。32token演示超过历史4token验证范围，保留范围提示，不扩写历史资格。

测量只提供 baseline、measure、report，绝不调用enable/disable/detach。故障生命周期由独立dcat控制；测量失败保留第一错误、卸载自己的观测器，并提示独立clean。测量窗口由可信宿主独占，不能混入普通用户流量。

原4题逐题逐位置比较：温度0、seed42、4token。第14行保留原有1至89的固定数字前缀。历史原件实际含8题，验证只选择原件P1至P4形成比较视图，原件和数值不改；8题扩展另列，不与4题汇总强行相等。算法不调参凑数。模型logits、采样分数和API prompt NLL分别标注。

## 用户截图

按负责人最新安排，发布和 yellow-kit 蓝区实跑完成后，今晚只准备截图清单和一条启动命令，不启动截图服务。明早负责人确认后再启动演示服务并隔离卡2/5，提供实际socket与环境文件。负责人运行 demo.sh，通过 script 保存终端记录并截图。截图没有收到前不创建假截图，不把自动日志称为负责人截图；收到后核对命令、结果、clean和audit，生成索引。

实际服务会生成 `owner-demo-ready.json` 和 `row18.env`、`row14.env`、`row7.env`。在124宿主机选择一个环境文件执行 `source <实际路径>/row18.env`，再用 `script -q -c 'sh <实际源码路径>/tools/legacy-cfe-bin/demo.sh 18' <新终端记录路径>`。其他两行相应更换行号与环境文件。不要在同一时刻开启两行；每次记录都包含 clean 和 audit=0。完成后创建 ready 文件中列出的 `owner-finish`，服务执行最终审计并撤销隔离。该交互窗口最长55分钟；到期执行清理并停止本任务服务，不留下持续占卡监控。

## 回退

保留P5-B原wheel及登记。回退必须排空/关闭当前故障并确认资源零；恢复无法证明则隔离并重建服务，不把旧客户端或旧socket接到新Worker。禁止用未验证环境夹具改写真实身份。
