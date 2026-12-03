# R7 守卫审查与实施边界

先于R7产品修改形成。分类依据用途与真实对象寿命，不按异常字符串批量关闭。验收模式保留原策略；正式模式按负责人附加任务执行。未在下表放开的页面归属、非目标KV字节、lease、storage、stream排空和所有权守卫全部保留。

|守卫/位置|阶段和分类|作用|处理|
|---|---|---|---|
|`EXTERNAL_PRODUCT_REGISTRATION_NOT_REVIEWED` / src/demoncat/runtime/vllm_ascend/worker_extension/product_binding.py:33|准入|外部v1只准验收|删除该限制；改由正式L3、环境和实现身份授权|
|`mode='PRODUCT_ACCEPTANCE_ONLY'` / src/demoncat/runtime/vllm_ascend/worker_extension/persistent_cli_capabilities.py:36|准入|持久v2固定验收模式|正式注册时提供PRODUCT_REGISTERED及准入SHA；验收保留|
|`EXTERNAL_V2_CURRENT_ACCEPTANCE_PERMIT_REQUIRED` / src/demoncat/runtime/vllm_ascend/worker_extension/external_persistent_runtime.py:81|准入|v2只认临时permit|已安装正式登记可替代permit，每次prepare核对|
|`SUITE_SERIAL_TP2_DEPLOYMENT_REQUIRED` / src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/bootstrap.py:67|准入|固定max_num_seqs=1|保留TP2/eager身份；并发配置只提示|
|`self.max_generation_tokens = 4` / src/demoncat/runtime/vllm_ascend/worker_extension/product_request.py:23|准入|生成上限4|正式登记跟随服务max_model_len和真实请求max_tokens|
|`self.skip.extend(request_range` / src/demoncat/runtime/vllm_ascend/worker_extension/product_request.py:113|准入|请求范围/单prefill/固定图片|正式模式政策限制改warning；视觉真实输入及28fresh条件保留跳过原因|
|`PRODUCT_BATCH_MAX_NUM_SEQS_EIGHT_REQUIRED` / src/demoncat/runtime/vllm_ascend/worker_extension/product_batch.py:52|准入|B8部署固定8|正式模式按服务配置，不改变eligible批次至少2真实decode请求|
|`diff=[k for k in IDENTITY_FIELDS` / src/demoncat/runtime/vllm_ascend/worker_extension/product_registration.py:131|准入|部署参数参与登记|服务参数只记录；身份必须包括驱动/固件，不能缺字段补默认|
|`LM_HEAD_SERIAL_REQUEST_REQUIRED` / src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py:90|证据/模型步骤|权重消费事件的请求归属|正式模式记并发归属未知；验收模式仍拒绝；权重字节/lease检查保留|
|`EXTERNAL_EVENT_REQUEST_MAPPING_UNPROVEN` / src/demoncat/runtime/vllm_ascend/worker_extension/product_request.py:251|证据/模型步骤|逐请求事件关联|串行仍精确；并发不能伪造归属，正式模式可记录unknown|
|`PRODUCT_SERIAL_SCHEDULER_CONTRACT_CHANGED` / src/demoncat/runtime/vllm_ascend/worker_extension/product_observer.py:62|执行所有权/模型步骤|单session对全局patch的拥有关系|不能简单删除后复用ids[0]；需整体并发会话边界，未证明时保留C并明确告知|
|`PRODUCT_UNRESTORED_OR_UNCOVERED_SITE` / src/demoncat/runtime/vllm_ascend/worker_extension/product_request.py:256|安全/模型步骤|尚有待消费/恢复对象|保留，按现有恢复边界B/C|
|`PRODUCT_DEVICE_CONSUMPTION_PENDING` / src/demoncat/runtime/vllm_ascend/worker_extension/product_observer.py:102|安全/收尾|设备仍读写活跃区域|保留，不强写旧快照|
|`PRODUCT_AUTOMATIC_WRAPPER_OWNER_CHANGED` / src/demoncat/runtime/vllm_ascend/worker_extension/product_observer.py:110|安全/收尾|包装所有权改变|保留C|
|`EXTERNAL_V2_ALL_RANK_DRAIN_UNPROVEN` / src/demoncat/runtime/vllm_ascend/worker_extension/persistent_product_host.py:36|安全/控制边界|所有rank实际读取排空|保留C，拒绝正常请求/enable|
|`EXTERNAL_V2_BYTES_NOT_RESTORED` / src/demoncat/runtime/vllm_ascend/worker_extension/persistent_product_host.py:210|安全/控制边界|真实字节恢复|保留C|
|`PRODUCT_RECOVERY_NOT_PROVEN` / src/demoncat/runtime/vllm_ascend/worker_extension/persistent_product_host.py:215|安全/控制边界|金丝雀与资源零|保留C|
|`LM_HEAD_REGION_CHANGED` / src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py:81|安全/模型步骤|权重有其他写入|保留C，不强行覆盖|
|`LM_HEAD_WHOLE_WEIGHT_NOT_RESTORED` / src/demoncat/runtime/vllm_ascend/worker_extension/qwen38/lm_head_provider.py:117|安全/收尾|完整权重恢复|保留C|
|`PRODUCT_BATCH_CANARY_REQUIRES_SERIAL_B1` / src/demoncat/runtime/vllm_ascend/worker_extension/product_batch.py:89|安全/受控金丝雀|恢复比较用串行金丝雀|保留；这不是对普通用户并发的准入限制|

单session的调度守卫不是可直接删掉的准入策略：AutomaticRequests持有一个ProductRequest及全局方法包装，ProductRequest仅以ids[0]绑定实际消费者。删除会把另一请求写入错记到第一请求，并可能在其他读取者未结束时恢复。R7放开服务配置和请求准入，不承诺该旧执行边界能并发注入；遇此边界保留C隔离提示。若要无C并发执行须另行证明多请求所有权与排空，不能用“归属未知”掩盖恢复风险。

LM-head是持久权重：全部请求读取同一受租约保护的张量，串行检查只用于请求事件归属；正式模式可以记录unknown，但区域值、派生副本和全rank恢复检查不变。KV页面归属与请求代际直接决定合法恢复，绝不按证据类删除。

D112批准后补充：Worker调度守卫原样保留。可信宿主ProductClient.request持有请求门锁直到响应消费完毕；PersistentProductClient.request已有完整请求锁；B8不持串行门。排队本身不产生拒绝或C。绕过可信宿主直接访问私有backend不在保证范围内。
