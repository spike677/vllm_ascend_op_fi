# M 批次实现记录

负责人于 2026-12-07 确认“按计划实施”。开发分支为 `codex/blue-v11-multiimage-20261207`，起点 `a6af39ad`。当前是开发候选，不打标签、不切 LATEST；rc1 保持冻结，rc1.1 已取消。实时 GPU 队列仍由 `blue-v1.1-plan-20261206` 工作树的 execution-state.json 记录。

|任务|当前实现|尚须完成|
|---|---|---|
|M1|逐能力环境四态；已知源码身份或完整局部依赖 AST 契约；实际绑定、目标与 TP 检查；未知分支拒绝|无设备安装、实际实例绑定复核、缓存失效与逐能力依赖覆盖复查|
|M2|日常 inject 专用内部验证入口；基线→开启→验证请求→owner/代际/调度帧/真实消费核对；失败标准 clean、完整输出恢复、双 rank 审计|服务路由无设备验证；A2 正例及“点存在但未执行”负例|
|M3|list/show 四态和原因，show 环境身份；未验证警告；JSON 原件保留完整证据|实际环境回显核对|
|M4|0.30 源码夹具初筛已记录，尚未实施语义适配|norm、PreparedLinearInput、PCP、decoder、RoPE 及黄区清单|
|M5|沿用已构建 postwrite/HCCL 的 V07 工具|环境组合包与 ABI/依赖清单|
|M6|待办|预检脚本、中文环境兼容说明|
|M7 export-cfe|PENDING_YELLOW_Y1_RULES|等待 ELF 字符规则、占位符展开及缺值行为、退出码原文|
|M8 dcat_compat|PENDING_YELLOW_Y1_RULES|同上；不把预期占位符转换当作已验证规则|

## 已实现边界

源码 SHA 仍记录身份；漂移时自动检查函数签名、调用集合、返回表达式、整个相关类及局部辅助定义、模块级导入和常量。只改注释或无关函数不需要人工增加文件 SHA。调用集合相同而计算表达式、常量或辅助函数改变，仍为 unknown。动态全局查找保守地纳入全部本地定义。运行时绑定、布局和现有消费者守卫继续执行，不能由 AST 检查替代。

所有环境探测通过但没有该精确环境验证记录时，状态为 available_unvalidated，默认允许尝试 inject；这不授予 L3。CPU 模拟单独标注，不能生成已验证环境。M3 不把缺少探测字段的旧回包显示为可用。

验证请求由启动时的 `DCAT_B3_VALIDATION_CONFIG` 和 `DCAT_B3_VALIDATION_SHA256` 固定。缺件先拒绝开启。清单为 `dcat.inject-validation.v1`，包含 profiles 和内部配方到 profile 的 recipes 映射；profile 为 text、b8、8k、vision、communication。每阶段最多120秒、生成1/4/8 token、不流式、不执行NLL/PPL题套。B8使用8条输入，8K使用4097–8184个明确token，视觉使用真实图像请求。最终示例清单和启动配置随M6提供；本记录不宣称已具备A2可执行包。

控制锁期间外部请求排队，内部验证直接调用同一服务对象，不通过外部HTTP入口重入锁。消费计数绑定本次owner、代际、recipe SHA、实际请求ID和完整调度帧；Batch必须实际出现合批；LM-head合法非目标rank仍须真实消费。零命中、缺消费、旧计数或缺rank不能返回成功。

验证失败先排空引擎，再标准clean；完整输出与基线一致且审计归零，返回4并允许服务继续。任一步无法证明，返回5、readiness不可用、阻止新业务和enable，提示重启专用实例；不恢复别人的暂停。首个失败保留，清理失败另列。没有安装故障时不执行clean。

## 验证和限制

当前CPU门禁290项通过。11个固定0.26源码入口和11份仅注释漂移样本通过契约检查。公开0.30只有gdn.kernel、rope.kernel两个局部契约相同；其余9个保持unknown。这是源码初筛，不是0.30兼容验收，更不是61项Python能力通过。

第39行的QuantMode、故障数学与Native不修。quant.py的改动仅把原有源码/布局检查抽为逐配方预检，避免一个不适用配方阻止整个目录构建。M1、M2增加准入和证据流程，必须以新候选的安装、服务和A2证据判定，不能沿用a04的成功作为新实现成功。

新增M7/M8依据附件1e2573fe，SHA256 `75d33a2cfdf6ace3c425f794ecdd4cdc7ee4cdbaf3af6312c373b08ee1af5d46`。黄区仅改CFE、合并脚本、兼容入口、dcat仓库和黄区文档；wheel、Native、dcatpfi-b3-registry不动。黄区实测是用户转述结论，原件留黄区；待收到Y1原文才确定M批次的实现。
