# 49项：黄区0.26与0.30适用性预判

这是部署前预判，不是现场验收、正式资格或0.30兼容性声明。0.26使用现有已审查源码时可逐项检查；0.30没有足够的实际源码/签名证据，不把版本号相同或较高当作兼容证明。

|精确机制|必须保留的技术边界|黄区0.26|黄区0.30 / CANN9.2.1|
|---|---|---|---|
|`external.row2_faulty_requant`|W8A8权重/scale和量化apply源码、物理存储、独占租约与派生缓存边界|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row2_param_perturb`|W8A8权重/scale和量化apply源码、物理存储、独占租约与派生缓存边界|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`3.act_fn_output_mantissa3_round`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row6_rope_clip4096`|8K配置、真实4096位置阈值、旋转实现和后续Attention消费者|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.module_input_gain`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.mlp_output_rows`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.quant_result_saturation`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`quant.batch_shared_scale`|W8A8 DynamicQuant/QMM、多请求同decode批次、B8部署和串行B1金丝雀|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`10.qmm_pertoken_scale_gain`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`11.faulty_requant_half`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row12_lm_head_weight`|LM-head权重分片、目标词表rank、非目标rank零写入守卫、权重字节恢复|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_int8_token_post`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_int8_head_post`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_fp8_token_post`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_fp8_head_post`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_int8_token_pre_saturating`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_int8_head_pre_saturating`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_fp8_token_pre_saturating`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row14_fp8_head_pre_saturating`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`15.alias_detach`|真实Attention output写入/读取或合法query分区；ND代理身份不扩大为原硬件机理|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.conv3d_compute_downcast`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`17.spatial_padding`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.conv3d_output_gain`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`18.api_half`|AscendGemmaRMSNorm / 融合RMSNorm输入输出契约、真实消费者和固定命名变体|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row19_bf16_reverse_splitk`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`20.buffer_substitute`|postwrite Native制品SHA、CANN/torch/torch_npu ABI和实际映射库身份；各自真实消费者|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|NOT_APPLICABLE_WITH_EXISTING_NATIVE: 9.1库不能直接在9.2.1使用；新构建/ABI需独立审查|
|`20.operator_input_precision_transform`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row21_param_perturb`|W8A8权重/scale和量化apply源码、物理存储、独占租约与派生缓存边界|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`22.wrong_row`|融合mRoPE/旋转站点的实际输入输出与位置范围|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`39.output_proxy`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row24_exponential_noise`|真实sampler及指数噪声站点、温度和seed；不保证logits变化|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`26.fia_destination`|postwrite Native制品SHA、CANN/torch/torch_npu ABI和实际映射库身份；各自真实消费者|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|NOT_APPLICABLE_WITH_EXISTING_NATIVE: 9.1库不能直接在9.2.1使用；新构建/ABI需独立审查|
|`28.fia.query_partition_proxy`|真实Attention output写入/读取或合法query分区；ND代理身份不扩大为原硬件机理|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`18.variance_over4`|AscendGemmaRMSNorm / 融合RMSNorm输入输出契约、真实消费者和固定命名变体|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`18.variance_under4`|AscendGemmaRMSNorm / 融合RMSNorm输入输出契约、真实消费者和固定命名变体|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`31.scale_transfer_break`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`31.dequant_requant_path`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`32.conv3d_input_e4m3range_fakequant`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.conv3d_internal_recompute`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row37_rounding_trunc`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row38_entry_int8`|all_reduce入口、TP组成员、实际shape和dtype；16 token范围|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row38_hccl_int8`|HCCL量化Native制品SHA/ABI、实际TP组和两rank通信；16 token范围|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|NOT_APPLICABLE_WITH_EXISTING_NATIVE: 9.1库不能直接在9.2.1使用；新构建/ABI需独立审查|
|`39.matmul_range`|既有量化/线性/激活站点、具体named_modules、源码SHA与签名、真实消费者及恢复守卫|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row40_in_block`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`external.row40_cross_block`|16层完整Attention的KV布局、请求/槽/页面代际、写入和FIA消费者；attention_v1源码SHA|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`41.tail_column`|postwrite Native制品SHA、CANN/torch/torch_npu ABI和实际映射库身份；各自真实消费者|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|NOT_APPLICABLE_WITH_EXISTING_NATIVE: 9.1库不能直接在9.2.1使用；新构建/ABI需独立审查|
|`20.operator_input_precision_transform.bits4`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`20.operator_input_precision_transform.bits2`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
|`20.operator_input_precision_transform.to_fp16`|真实视觉Conv3d路径、图片身份/grid、dtype与参数签名；文本不能证明视觉适用|UNVERIFIED_ENVIRONMENT: 仅硬件/驱动/固件不同不整体拦截；目标、源码/签名及各原守卫通过才可用|SOURCE_REVIEW_PENDING: 不因0.30版本号整体拒绝；目标或源码/签名不符则仅关闭本项|
