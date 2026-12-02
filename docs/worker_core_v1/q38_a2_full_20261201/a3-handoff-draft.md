# Qwen3.8 完整 A2 v1：合入与 A3 验收草稿

状态：**尚未交付、不可据此启用未登记组合**。持久类实现及所需守卫、恢复和可信 bootstrap 已迁入安装包，原实现 `ccd0390b6ccbb0497fdf86b6cab12e3ab21924175c06f7a57007bd49957bb225` 因负责人新增逐项收尾门禁要求，降为历史候选，等待重新冻结。当前代码 A2 文本入口 36/36 通过（包含 14 个持久变体），三份 wheel 的无设备安装和完整 CPU 门禁通过；最终 49 项三循环、跨进程回归及 P5 仍在推进。旧 `730b2e9b…` 身份因执行代码未完全纳入产品而作废，不能沿用其结果。本文不改变黄区冻结状态，不提供假定的标签、最终包 SHA 或 A3 资格。

## 取件及身份

最终以 delivery.json、manifest 和 SHA256SUMS 为准。核对分支提交、ZIP SHA、解压后逐文件 SHA、实现身份和原生库构建身份。清单不得包含自身。只有通过无设备安装检查的最终目录可用于移植，开发工作树或单个历史回执不替代交付物。

DemonCATPFI 模块范围为 fault_injection、src/demoncat/runtime/vllm_ascend/worker_extension、dcatpfi_tools，以及对应工具、测试和说明。公共引擎与生命周期只保留一份。黄区 C++ dcat 不在本次蓝区源码中；通过书面契约和 dcat-test-vectors.json 验证兼容，不宣称蓝区构建或测试了黄区 ELF。

当前 Python 入口为 dcatpfi-registry、dcatpfi-product、dcat-compat。dcat-compat 是测试兼容层。登记工具的 list/show/validate 不能授予资格；PRODUCT_REGISTERED cfe 只含 FORMAL_PASS，ACCEPTANCE_ONLY cfe 只含 CPU_PASSED/DEV_VERIFIED 并注明未验收。A2 BLUE_COMBINATION 不可转换为 A3 登记。

## 启动及准入

每个作业只编写一个 job.env，由统一启动器生成 cmd.sh。复用服务前先停止旧 API server，确认健康检查对应新 PID。每项两个 owner 必须是同组真实 Worker，不能通过重启模拟恢复。

当前蓝区 job.env 字段：CASE、IMAGE（完整digest）、SOURCE、MODEL、CARDS（2,5）、TIMEOUT_SECONDS。这是 A2 执行器限定模板；移植 A3 时使用负责人分配的卡位和端口，不能把蓝区设备号直接抄入 A3 作业。

加载模型前在目标镜像检查：全部模块导入、真实模型类解析、源码及模型制品身份、每个命名变体的准入路由、CANN/Native库构建及加载身份。错误一次性列出。随后完成独立 HCCL/设备检查，再加载模型。不得因未映射设备时的失败伪造 NPU 初始化成功。

普通文本档以实际参数为身份：TP2、PP1、DP1、eager、BF16 KV、blockSize128、单请求单chunk、1024上下文、4生成token、无prefix cache/异步调度。特殊档独立登记：Batch允许实际decode批内多请求；第6行使用已批准8K部署；38使用已批准16token范围；视觉必须发送真实图片请求。不得以普通C0范围替代这些专用档。

## Native 构建

Qwen路线使用现场实测 CANN9.1.0。库需在该路线重新构建并审查，不拿另一个CANN或A2文件名当作A3合格证据。固定源码、不加载模型、无设备容器中运行：

```sh
python tools/build_native_regions.py \
  --source "$PWD/fault_injection/native_adapters/postwrite" \
  --sdk /usr/local/Ascend/cann-9.1.0 \
  --output /work/native-build-q38-v1
```

输出目录必须不存在且位于源码目录之外。保留 receipt.json、编译器版本、全部源文件 SHA、recipe/命令、实际加载 CANN、ELF及库 SHA。CPU/符号检查成功不等于NPU验收通过。Native准入仍核对已审查的精确产物；若新构建SHA不同，按新组合审查，不修改文件或伪造sidecar绕过准入。

## A3 必须实测

- cache实际block数、slot/page归属和复用边界，不沿用A2值。
- HCCL实际入口、TP组成员、rank映射和缺rank负例；不通过减小TP伪造负例成功。
- 视觉输入、图像像素身份、Conv3d真实调用与消费者；不能用文本或dummy激活替代。
- 持久权重census：量化主体、NZ物理存储、padding、scale及派生副本；总备份预算256MiB，独占并排空后修改。未证明的别名或派生副本不得注入。
- 第12行按真实词表分片归属记录，无目标行的rank如实守卫，不制造写入次数。

## 每项验收及回传

每个owner执行正常请求、开启后真实请求、OFF新请求、health新请求。故障期间全rank每次合格调用持续触发，统计 observed/eligible/attempted/applied/changed/consumed/restored/failed。要求failed=0，所有eligible闭环；changed小于applied合法，changed_elements另列。

真实消费者须有对象/存储、stream及实际算子读取证据。恢复检查区域字节、资源/审计为零及完整hidden/logits全部生成步；比较fingerprint，不比较含随机id/created的整个HTTP JSON。

效果记录输入/输出改写、配对算子输出、真实API token_logprobs/top_logprobs。不能用token不变断言无变化。固定0.26效果请求使用`return_tokens_as_token_ids=true`保留不同token的独立概率键；text原文仍保留。不能把多个特殊token解码为空串后合并的字典当作完整top5。非有限输出若导致API无法序列化，保存原始HTTP错误及底层logits证据，不伪造概率或直接宣称通过。

适用负例包括缺许可、未知机制/参数、范围/布局错误、无目标/消费者、重复控制、owner代际错误、未恢复资源，以及外部operator授权。只观察到错误码而缺后续资源/正对照证据，不能完成登记。

最终用户链路依次 list → show → inject → 真实请求 → query → clean → audit=0，至少覆盖公共、外部和持久权重各一项。参数不透传：v1 只用命名变体，额外参数按已确定契约拒绝。会话摘要以实际产品能力查询为准；本阶段的入口检查不能代替最终用户注入链路验收。

## 失败及次数

采用第四部分原文的 ENV/RUNNER/ADMISSION/PRODUCT_EXEC/EVIDENCE/IDENTITY/MECHANISM 分类。每机制每部署最多两次正式机会；已真实执行后失败不能改写成环境错误。证据缺口不重写原attempt，不能恢复证据就不提升状态。同因修复三次仍失败即停止该项并报告。所有证据目录只追加，不覆盖历史失败。

蓝区开发回归与正式冻结验收分开计数。待最终P4完成后，本草稿补充精确包身份、已登记项、关闭项及原件索引，再随唯一最终交付包发送。

## 持久实现随包提供

使用安装包的 `demoncat.runtime.vllm_ascend.worker_extension.qwen38`，不要从 experiments 注册 provider。部署通过本地可信初始化绑定现有 authority/鉴权回调，并调用 `configure_qwen38_bootstrap`；公开 RPC 不创建权限、不接收任意导入路径。接线示例及全部依赖清单见 `execution-migration-20261202.md`、`execution-scope-migrated-20261202.json`。A2 固定源码守卫不代表 A3 源码天然匹配，遇到差异按部署组合重新核对，不能删除守卫绕过。

逐项收尾、唯一 A2 登记边界、黄区可信接入步骤和待批准的新组合草案见 [item-closing-and-scope-20261202.md](item-closing-and-scope-20261202.md)。
