# 常见错误说明

|错误码|原因|处理|
|---|---|---|
|PRODUCT_ATTACHMENT_CONTRACT_REJECTED|当前配置不满足注入条件|检查部署、许可和目标配置|
|SERVICE_INDEX_FILE_MISSING|找不到故障控制服务|启动对应 profile 的服务后重试|
|PROVIDER_UNAVAILABLE|注入能力未获准启用|检查验收许可或正式登记|
|PRODUCT_PROFILE_UNKNOWN|部署配置不存在|选择已配置的 profile|
|OWNER_MISMATCH|当前会话由其他 owner 持有|由原 owner 完成关闭和恢复|
|PRODUCT_AUTOMATIC_WRAPPER_OWNER_CHANGED|包装所属会话已改变|保留审计原件并恢复原会话|

回显仅显示中文原因与是否改动，错误码保留在 JSON。无写入且服务健康时显示“未改动，服务可继续”；已知写入时显示“已发生改动，恢复未证实”；其余为“改动状态未知”。后两者提示暂停新流量。
