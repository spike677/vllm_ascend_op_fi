# ca63 单一候选回归执行记录

候选代码固定提交1aa0d59d，不接受执行中修改。冻结身份见 implementation-state.json/frozen_candidate。阶段1已于本轮重跑无设备658/658，通过后推送5573ad07。外部控制与复核脚本位于 tools/，不进入ca63 wheel、源码清单或Worker安装目录。

## 窗口顺序

|窗口|名字数|范围|控制模块|
|---|---:|---|---|
|R1|21|模块13+量化8，max-num-seqs=8|冻结quant窗口；外部控制器组合冻结module/quant用例|
|R2|8|权重8，含词表分片与真实ACL恢复|contract_b_parameter_window|
|logits|4|LM-head与logits|contract_b_logits_window|
|vision|5|真实视觉塔|contract_b_vision_window|
|rope|2|位置与8K|contract_b_rope_window|
|sampling|1|实际采样噪声|contract_b_sampling_window|
|collective|1|通信入口|contract_b_collective_window|
|attention|1|denominator|contract_c_attention_window|
|kv|10|post/generic KV|contract_c_kv_window|
|pre_rope|4|pre-RoPE KV|contract_c_pre_rope_window|
|native_hccl|1|真实HCCL|contract_c_native_collective_window|
|native26|1|Native residual错写|contract_c_native_row26_window|
|native20|1|Native量化输入|contract_c_native_input_window|
|native41|1|Native新V尾部|contract_c_native_tail_window|

R1→R2逐个窗口，关闭后封存原件、独立复核才计数。通过两窗口后更新黄区方案和执行任务书交负责人批准；其余32项继续，不等黄区审批。Native三行不合并窗口。所有窗口新进程重新绑定、只用空闲2/5、/home至少10GiB、上限7200秒、不停止其他任务。超时先标准clean取证，最终只停本任务容器，恢复未证明则禁止后续窗口。

## 外部控制器的边界

run_ca63_regression_window.py先核对465文件和本轮无设备回执。R1不重写冻结case：导入原模块检查与量化检查，在一个服务中按13+8顺序调用；同一c22请求、seed和顺序，M2内部验证算第一条故障请求，绝不重放或重置计数。R2和后续组直接调用冻结组窗口。复核脚本读取原件，不修改原件或把两个历史窗口拼成R1。

单项失败时保存首次捕获错误，停止本控制器启动的观测，查询双rank实际状态；已有clean失败、recovery_required或owner不一致直接停止。尚有本组owner时执行标准clean，资源归零、health200、完整新恢复请求与c22一致后才继续下一项。失败项不计通过，不自动重试、不修改产品。任何共享恢复失败禁止下一窗口。

## 统计与审批

三个数独立：历史各候选61/65；ca63新回归x/61；当前部署可开启x/65（服务停止即0）。每条新通过证据替换a2-65-progress.json的evidence，并保留historical_evidence。失败先定位到差异清单再报告，ca64须负责人批准。C02/C23/C36/C37/C38变化全61重跑，其他变化按影响组+R1重跑。标签、rc1、LATEST及L3不变。

黄区只读原件仍未收到：已检查本地档案，目前只有文字回执和所报告的两个归档SHA。没有用文字摘要替代事件原件生成通过结论；kit-a5保持不变。
