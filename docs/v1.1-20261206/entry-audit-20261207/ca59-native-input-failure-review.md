# 第20行基线拒绝与修正范围

ca59窗口445.83秒；尚未inject，双rank审计零。原件归档SHA bb24dc4675d97e85ffe1913918bc95e00d1b012042545f1602f1e85e616e8df1；原件清单5ed037012622474203b4880d84354bd8cf67d8b1ede2456541eeacc2b1e6c59f。

原因：通用review_float_pages还追踪QMM输出的下一数值消费者，线性attention的split未在该数据流规则中审定；C28实际契约是DQ读取原输入并恢复，随后QMM读取对应q/scale。C04/C05/C28均不要求C02/GDN授权。

ca61仅为Native输入路径调用现有join_float_apply，保留完整schema、真实标量选项、同site/frame/有效行、量化对、权重/scale/bias、实际apply返回检查；新增每帧全目标覆盖。通用quant_contract_join.py字节不变，未给C02/C03绑定，Prepared仍未知。负例证明错误scale、缺目标、其他handler及无数值消费者的通用输出路径仍拒绝。

用新审查重读封存原件，两rank各704条通过，仅为基线观测，不计故障通过。ca61将做本轮第2次修复验证；若仍不通过，保留原件并按单项阻塞处理。
