# 黄区接入结论登记（用户转述，2026-12-07）

**黄区实测结论，原件留在黄区。** 只核对了本地存档文本完整性（4,479字节，SHA256 1a2c2e80898561fc4afafd3728c7cc331cc34adcfc33cd87b4f6f293186799e2）；未取得或复核现场ZIP、CFE、入口程序和逐请求原件。下文现场SHA和通过结论均为用户回报，不能替代蓝区独立复核。

## 已报告完成

- 方案B：新CFE调用独立dcatpfi-b3-registry，原registry与旧功能段保留。兼容入口将带点公开名转成十六进制section；CFE +/?/-此前手改为字面十六进制名。该接入方式已跑通，尚待按新任务脚本化、正式化。
- 下载和校验通过；报告代码包及145个使用包文件完成校验。该计数按原文记录，不推定与蓝区归档文件计数口径相同；现场使用的蓝区包完整SHA未在本段回报给出。
- 安装退出0、PRODUCT_IMPORT_OK；export-cfe为65项且与包内registered.cfe一致；readiness、bootstrap及双rank audit通过。
- quickstart.sh退出0，weight.requant_bias的4/8 token恢复均equal=true。
- 共6个代表项完成恢复比较与双rank审计；文本没有给出六项完整名字及逐项退出码，不补猜测。最终双rank audit均PASSED、owner空、资源零。
- list最终778行，包含旧功能与65个新公开名。专用服务已停止、使用的卡已释放；现有其他服务未动（以上均为现场报告）。

## 差异、未做项与后续

|事项|回报事实|登记处理|
|---|---|---|
|多余参数|inject weight.requant_bias 1退出0并注入，预期2|负例未通过；Y3修兼容入口，Y4复测|
|旧名18.api_half|当前CFE无此名，退出4|不能算预定旧名样例已验证；Y3明确旧入口路由后复测|
|rope.position_row_swap|4 token基线/故障/恢复均为ZEBRA-，未见文字变化；恢复与审计通过|如实记录；不把恢复通过当成文字异常已观察到，文档沿用历史2/16效果范围|
|镜像与版本|镜像ID为0fbbc7c5…，不同于基线c9c9432b…；vLLM发行字符串0.26.0+empty|记录差异；版本/已执行源码守卫通过不证明所有未执行路径兼容|
|组合服务|未执行|Y5另做vision.spatial_padding、quant.batch_scale_crowding、rope.position_clip、comm.allreduce_quant.native；不能写HCCL已通过|
|文本55项全量|未执行|新任务明确不要求全量重跑，记录范围，不作为待补55项排队|
|文档|系统设计DOCX结构检查完成、PDF未导出；使用说明PDF已导出，未逐页检查全部290页|Y6补系统设计PDF并检查改动页；不记完整视觉审查通过|
|Y1/Y2规则|正式ELF不展开#mechanism#、不能直接识别点号名；未给出完整字符/展开规则|$mechanism$只是下一步预期，等Y1规则文本再定；Y2不能沿用手改产物|

现场软件简写版本按回报记录：vLLM0.26.0（发行元数据0.26.0+empty）、vLLM-Ascend0.26.0rc1、CANN9.1.0、torch2.10.0、torch_npu2.10.0.post4。未据此补写驱动/固件精确值或未知版本后缀。模型目录只读；config.json SHA仅证明配置文件，不当作模型全部权重制品SHA。

## 现场最终SHA（黄区报告，蓝区未验原件）

|对象|SHA256|
|---|---|
|merged_cfe|55621f28d316a72b3b2ff6b30b8d46eab36bb671b1d35d253c3dad9b3726f7c4|
|scheme_b_added_cfe|6987d8de5742dcaa9af3c42e16932dd0091dcea00f0a5efc6ed4a02233878d9d|
|original_dcat_elf|1bc497e47f5d132d074b01f73c1a24be1bc13ad2cce110518bdcb12a65b20431|
|compatibility_entry|bfcdf1552064543a1d9279f9d47275c64273c1d6eebe59f414571e4e368f8427|
|registry_entry|478a51c8ba88bf1221b315ec6c65804dc5a92a0963540fb758e99d2ce0aeb618|
|original_cfe|5251e0cad097b5e428fcb2aba1cf02dc6ca3fed108684357b4a2f3c3c50a86b9|
|reported_delivery_zip|d489f69d0af32d672c58680cc5b8345aedb62750407b92b7821844e324b13100|
|model_config_json|191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab|

这些SHA是本次已报告手工接入阶段的产物身份；Y2/Y3重新生成/合入后须报告新的SHA，不以旧值冒充后续最终值。registry入口SHA未附明确定义，保持“入口文件”口径，不当作wheel、源码包或整个安装目录SHA。

Y7须补：Y1规则原文及退出码；Y2转换规则/65项差异核对/CFE SHA；Y3版本/SHA/测试数；Y4/Y5逐项名字、实际退出码、4/8恢复及两rank审计；Y6文档版本/SHA/检查页；回显差异及未做原因。仅接收去标识后的结构化文字，按黄区自证结论更新登记，不要求传原件。
