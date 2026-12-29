# 开发者指南

下文简写的 `bindings/`、`effects/` 和 `service_release/` 分别位于 [fault_injection/b3/](../fault_injection/b3/)、[dcatpfi_tools/](../dcatpfi_tools/) 和 [tools/](../tools/)。

[首页](../README.md) · [部署](../MANUAL.md) · [开发](DEVELOPER_GUIDE.md) · [机理](ARCHITECTURE_AND_41_MECHANISMS.md) · [宿主](TOOLREPOSITORY_INTEGRATION.md) · [A5](A5_ADAPTATION.md)

按工作选择 [第一天](#day)、[四条调用链](#trace)、[切换注入位置](#switch)、[8 个通用操作](#effects-index)、[41 行精准索引](#positions) 或 [A5 源码](#a5)。运行时遇到分支不可见，先看[能力边界](ARCHITECTURE_AND_41_MECHANISMS.md#limits)。

<a id="day"></a>

## 第一天怎样验收改动

> 第一天的验收目标是能从一个公开名找到写者和首读者，设计一个必须拒绝的反例，并说清 clean 之后还需要哪份证据。

### 一天走完一次故障

| 时间 | 动手做什么 | 交付给同行的证据 |
| --- | --- | --- |
| 09:00 | 读后续目录，核 CLI 和 Worker 来源。 | 用安装路径和摘要说明当前实际加载哪颗 wheel。 |
| 10:00 | 离线跑通有限复读、投机对齐和分页保护用例。 | 画出第一个有效请求到采样行的对应关系。 |
| 11:00 | 跟读命令到真实执行的四条路径。 | 给每条路径各选一个断点和一条恢复断言。 |
| 14:00 | 在索引中搜索 quant.saturation 和 norm.output_gain。 | 说出它们各自的 Role、首读者和允许修改的张量。 |
| 15:00 | 做一次离线筛选和清单替换。用不匹配的读者做反例。 | 保存原始摘要、派生清单和新审核报告。无需占用设备。 |
| 17:00 | 复盘异步错槽、复制头误判和超预算恢复。 | 区分正常跳过、真降级、预检拒绝和终止隔离。 |

### 按问题选择章节

先读第 01–03 节定位包、运行 CPU 夹具和理解四级判定。第 04–08 节走读四条调用链，第 09–14 节给出配置、扩展与排障方法。之后是 8 个现象、41 个主行、36 个操作槽位的实现索引及跨版本证据。

### 代码定位约定

路径从本仓库根目录起算。源码索引中的 .py 后数字为生成时的定义起始行。每个入口用 AST 确认定义存在，后续变更请按类与函数重定位。静态找到函数不构成真实命中。

黄区用 W10 复验 44 段宿主配置，A5 以 W11 的镜像模拟为限。W9 实卡窗口和宿主验收见配套文档。下文索引以仓库代码定位，运行时以已安装版本为准。

## 01  从入口识别实际运行的代码

```text
dcat / dcatpfi-registry  ->  dcatpfi_tools.service_entry.run
    Effects    -> effect_client.route -> Socket or HTTP
    Precision  -> b3_cli / b3_registry -> private Socket
    Worker     -> demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension
```

| 目录或文件 | 先看什么 | 容易走错的路 |
| --- | --- | --- |
| pyproject.toml、setup.py | project.scripts 与 ProductSources.find_package_modules 决定命令和入包模块。 | 源码树中能 import 的文件未必存在于安装包。 |
| src/demoncat/runtime/vllm_ascend/worker_extension/ | __init__.py 的统一扩展按方法延迟导入，两条 RPC 共用控制锁。 | 其他年代的 extension.py、实验 collector 不等于当前默认入口。 |
| dcatpfi_tools/ | service_entry、service_control、service_dedicated 与 effect_client、effect_worker。 | 旧类名只作兼容。effect_worker 与 service_dedicated_worker 仍含真实处理函数，不能整文件删除。 |
| dcatpfi_tools/effects/ | runtime 隔离私有方法，control 负责全组协议，rows 负责行归属。 | 现象算法仍在同级 effect_distribution、effect_channels 等文件。 |
| fault_injection/b3/ | service_catalogue 定义契约，service_composite 管生命周期，service_* 包含真实数学与读边。 | 批次和分析标签不参与路由。 |
| b3/bindings/ | declarations、adapters、interfaces、registry、execution 和各角色实现。 | 只登记分支不会自动创建执行器。 |
| models/ 与 tools/ | 外置清单、model_manifest、service_release/gate.py 和 effect_receipts.py。 | 开发和审计工具按交付清单提供，非通用运行时入口。 |

### 历史 Native 实验的准确边界

当前主干移除了旧 C++ 实验目录、头文件和仅供旧 DSO 使用的辅助模块。正式服务直接使用 Python wheel，不需要编译实验源或配置 LD_PRELOAD。已冻结版本按各自的 RECORD 核验。

## 02  离线调试与可重复的第一组测试

在源码根目录操作。选择已有 CPU Torch 的隔离环境，WHEEL 指向核验过的本地包。命令在新的临时目录安装，避免从当前工作树误导入同名包。源码测试应搭配同版本 wheel。

```bash
R=$(mktemp -d) || exit 1
SITE="$R/site"
T="$PWD/tests/product_tools"
python -m pip install --no-index --no-deps --target "$SITE" "$WHEEL"
(
  cd "$R" || exit 1
  export PYTHONPATH="$SITE:$T"
  python -B -c 'import dcatpfi_tools as d; print(d.__file__)'
  python -B -m unittest -v test_effect_linear test_paged_guard
  python -B -m unittest -v test_sibling_cfe test_a5_operators
)
```

test_effect_linear 模拟验收结果和本秩分片，不能代替昇腾内核。test_paged_guard 用多线程屏障模拟各秩，重点观察单侧提前返回、坏地址和恢复错误。找不到依赖时，先查 Python 解释器与 site，再查测试夹具。

### 看清模型清单的输入与输出

```bash
python -I -B tools/model_manifest --site "$SITE" draft "$MODEL_DIR" \
  --profile lab_dense --output "$R/lab.model.json" --report "$R/draft.json"
# 人工审核后，在另一份独立批准记录中取得 APPROVED_SHA256
python -I -B tools/model_manifest --site "$SITE" check "$R/lab.model.json" \
  --expected-sha256 "$APPROVED_SHA256" --metadata "$MODEL_DIR" \
  --report "$R/check.json"
```

输出路径须未占用。可信 CPU 模型可额外传 --modules，提供 tools.model_manifest.draft.module_tree(model) 的结果。核对索引与形状、浮点或量化族、层根、KV 共享和读者。不要让未知模型代码借清单生成在宿主上执行。

### 先做一个失败实验

用未获批准的 SHA 做 check，应在静态核验即失败。随后在新副本中仅修改一个角色的 reader，不改对应 readers 条目，必须拒绝。若草稿留有未决定项，先填写证据再做正式 check。

检查 wheel 的 RECORD 与工具 gate.py 的 DYNAMIC。发布测试还要在离库目录验证安装、卸载及缺失动态模块会被拒绝。

## 03  四级判定与会话所有权

工程上先问“哪个角色受损”，再问“哪条代码读到错误”。下表以第 18 行为例。服务中的角色名、路径和实际算子是三个不同层次。

| 判定 | 代码入口与输入 | 成功证据或失败方式 |
| --- | --- | --- |
| ① 数学契约 | service_catalogue.py 的 CONTRACTS 与 Contract.role。norm.output_gain 对应 norm。 | 输入必须是刚归一化的有效行。Role 指定 read_normalized_query。不能提前修改输入冒充输出增益。 |
| ② 物理候选 | bindings/adapters.py 的 points(doc, role) 读取 layer_roles、family、root 和 path。 | decoder 按层型展开。非作用层排除，角色为空或有 status 时无候选。runner 或 model 路径按对象解析。 |
| ③ 在用代码 | bindings/interfaces.py 的 implementation、review、Interface.signature、Interface.review、pin。 | 从对象取 __func__，解包装，核参数绑定、调用、关键字与返回要求。读不到源码或关键读边漂移即拒绝。 |
| ④ 写者和读者 | bindings/branches.py 的 BranchSet.sites、select、receipt。专用 LinearBinding 另按 per_path 记录。 | 按对象身份和方法名去重，预先挂候选。真实命中的处理器记录首读，未走的分支为 0。 |

### 从候选进入一代

CompositePlan.resolve 组织需要组合的服务分支，CompositeSession.step 检查 key、阶段和 operation。drained 后才可 applied。失败分支进入 rolled_back 或终止隔离。单独的执行器也须服从服务控制器的同代条件。

QSA 主缓存提供可直接跟读的例子。QSA_BRANCHES 声明 independent 的 do_kv_cache_update 与 lightning_v2 的 pack_qsa_group_indices_npu，两者共享 generic_block_sparse_attention 读者。不要假定所有角色都经过同一个 BranchSet 实例。

### 哪些摘要是硬条件

模型目录元数据的 audit_only 用来回溯差异。外置模型清单原始字节、安装包摘要、内存算子身份和恢复字节仍要单独核验。整文件 SHA 无法证明 patch 覆写后的方法仍保留原调用关系。

<a id="trace"></a>

## 04  走读一　投机路径上的 effect.repeat

> 先给 effect_client.route、Sampling._target_call 和 effect_target.reconcile 设断点。三者分别回答请求是谁、哪些候选被改分、哪些位置真正结算。

### 从配置到活动代

service_entry.run 优先让 effect_client.route 识别现象名。_local 读取目标和配置，_run 处理预检、代号和本地回执。场景 1 由 effects/control.py 的 effect_command 与 broadcast 覆盖全部 DP。场景 3 使用回环 HTTP。两者都进入统一扩展的 dcat_effect。

effect_worker.dcat_effect → _State.perform → _create → Sampling.__init__ → RuntimeBridge。preflight 不留下活动钩子。prepare 进入 ready，inject 挂载期间先标 uncertain，成功后才是 active。

Boundary 保存原绑定与 vars(owner) 中是否已有同名值。Sampling.attach 仅给当前实例装包装。恢复时原来有实例值就放回原对象，原来从类继承就删除新增实例项。不能把临时 bound method 固化成实例字段。

### 从输入批次到目标采样

| effect_sampling.py | 处理对象 | 应核对 |
| --- | --- | --- |
| _frame、_target_frame | runner.sample 的 input_batch。登记请求 ID、槽号、跨度和已提交历史。 | 本帧 seen 初始为空。不能从上一批次猜测槽主。 |
| _shard、_verification | 按需包 shard_sampler_inputs 与 _verify，捕获本秩归属及实际参数。 | 空分片不得捏造候选。混合批次不能给所有请求套相同草稿长度。 |
| _target_call | 在 apply_sampling_params 前展开 [N,V]。Channels 选正文，Distribution.apply 在副本改分。 | 核槽、局部位置、草稿掩码和已处理集合。原生惩罚与选择照常执行。 |
| reconcile | runner 返回后按真实结果结算。 | 候选、已改分和用户收到词元各自计数。被拒草稿不得提交为历史。 |

_shard 和 _verification 只在适用分支出现。MRv1 的普通路径使用 sample。不要将投机拒绝采样器当作第 24 行的随机采样目标。

## 05  复读如何只落到正文

### 验证窗口的反例

一条请求提议 5 个草稿，另一条是普通解码。配置容量并不决定本次实际行数。先看 effect_target.spans，再由 shard_owner 和 verification 校对实际分片及验证轴。expand 使用本次有效映射和局部位置，绝不能把配置上限乘以请求数直接切片。

若两个草稿被接受，实际结算还可能包含一个补采词。拒绝尾部只能出现在候选统计。若全部提议被接受，额外词仍由原生结果决定。核验 draft_logits 缓存身份和输入张量原件，不能用结果行数反推每个分片的输入长度。

### 通道先判定，算法再改分

effect_channels.Channels.begin、advance 与 project 基于请求和已确认前缀工作。PairedTag 处理成对标签，Recipient 处理接收者协议。只接受当前回复合法的空闭合预填，历史轮次标签、残缺标签或截断片段不能授权新正文。

auto 对可识别协议保护推理和工具段。MRv1、裸文本或无协议模型走 generation。显式 body 缺少可靠协议时拒绝。换槽时按请求历史续接，结束或身份变化就丢弃旧状态。

effect_distribution.Distribution._repeat_id 寻找最近可延续片段，_ranked 从可用内容词中挑选候选。预算按行内分差与等级有上限地增加，不会强行写出一个词元。禁止扰动保留词、停止约束及非法字节片段。若 softcap=20 下分差仍大，应同时查看改分和最终复读率。

### quiesce 与 clean 的先后关系

先令 hook.stopped 为真并转 stopping，阻止新修改。等待在途调用和外部传输排空，核 owner 后 detach。逐秩验证 stopped、attached=false、pending=0 及挂钩归零，再比较恢复请求。

> 模拟 TP 空分片、压缩后局部位置变化、长正文换槽和另一个请求复用槽。任一场景中都不能重复消费同一候选或继承前一请求的正文权限。

## 06  走读二　量化饱和与尺度拥挤

入口为 #9 quant.saturation 与 #10a quant.batch_scale_crowding。以 W8 Dense 的动态线性分支为例。QSA 共享生产和 V4.1 索引投影需另看各自读者。

### 1　只在当前请求帧挂接

bindings/linear.py 的 projection_set 核验真实层与分片。bindings/execution.py 的 LinearBinding.attach 绑定 execute_model、prepare_inputs 和 projection_hooks。execute 建线程归属，prepare 先让框架产生真实 batch，再由 SqueezeV2.prepare 记录 request_rows 与 num_scheduled_tokens。

local_spans(rows, scheduled, local_rows) 要求双 OBSERVED、请求集合相等，各区间的长度等于本次调度计数。validate_spans 复核顺序、边界和相邻关系。没有受管帧的预热调用透传，帧内缺证据则拒绝，不能用张量行数补出请求。

```text
scheduled = {"A":3, "B":2}       local_rows = 8
A -> [0,3)    B -> [3,5)          padding -> [5,8)
x : BF16 [8,K]    q : INT8 [8,K]   s : [8] or [8,1]
W : actual shard   weight_scale : output channels
```

### 2　用同一包量化实参证明首读

Projections.linear_apply 确定 path、layer、x、spans。quantize 先运行 npu_dynamic_quant，确认来源与 pending 唯一。product 在 npu_quant_matmul 前取同一包。quant_squeeze_join.invoke_qmm 核整数码、逐词尺度与层权重来源，交真实消费者执行。

9 取 s′=s/256，重算 sat8(round(x/s′))。#10a 对同批多个请求的有效行取 max(abs(x))/127，再重编码。把第 7 行设为极大填充值必须不影响结果。只有一个请求时不能把多个 token 冒充批次。

### 3　异常与停注

GuardedBinding.dispatch_checked 记录 called 和 returned。调用前的可恢复观察错误只执行一次原生路径，调用后失败复用返回值。原生抛错或 QMM_INPUT_RESTORATION 等恢复错误必须外抛。clean 验卸钩、调度恢复和两类缓存回执。

## 07  走读三　分页 KV 写后首读

在 bindings/paged.py 从 validate_site 读起。注意力 forward 必须连接到 attn 和 o_proj。forward_impl 既能进入 forward_paged_attention，又能进入 forward_fused_infer_attention。PA 核对 _npu_paged_attention，FIA 核对 _get_fia_params 和 npu_fused_infer_attention_score。

### 在一次 DecodeOnly 内追踪

| 断点 | 现场对象 | 必须保留的断言 |
| --- | --- | --- |
| page_hooks、capture | 当前 self_attn、刚发布的 K/V 以及当前 query。 | 单请求、单真实解码词元，当前层拥有来源。 |
| _plan、snapshot | 读取当前层 block_tables、slot_mapping 与消费长度。 | FIA 与 PA 的实际参数分别在 fia_params 和 paged_call 再核验。 |
| addresses、pages | 规范化 [块,块内行,本地头,头维] 视图。按 L−1 反查分配的物理槽。 | 地址、页号、可见区和同页历史成立。表项不能重复或越界。 |
| changes、temporary | #14 仅压缩 K，#40 修改邻槽，#41 清尾。 | 保存受影响原件。写前和写后在同一复制组核对变换与身份。 |
| published、decide | 原生注意力只读一次临时槽，随后原址还原。 | 读取计数为真。自身恢复字节相等，最后才记 consumed。 |

### 复制比较是协议的一部分

paged_agreement.exchange、compare 和 decide 按同一步、同层和复制组对齐证据。不得在一个秩检测错误后提前退出，留下其他秩等待。受保护的拒绝要全组对账。若缓存还原失败，PAGED_RESTORE 不能降级为普通跳过。

28 复用可见页的核验逻辑，走 proxy 和 gated_read，改的是后继读者取得的输出。输入必须完全不变。滑窗仅比较可见区，不得把已回收的页当作历史供体。

> CPU 反例可令秩 0 的 slot 增 1，或向秩 1 的待核验张量引入非有限值。分别核对 PAGED_SLOT 和 PAGED_FINITE。原生调用计数仍为 1。另测同头跨零漂移，断言不拒绝且本地恢复摘要一致。

## 08  走读四　持久权重的双阶段恢复

2 weight.requant_bias 与 #21 weight.scale_corruption 的故障跨越多次前向。必须先核算全体物理区域，确认调度排空，最后才允许原址写入。

### 控制器怎样决定可以写

service_control.Controller.command 依次检查许可、发现、筛选及授权。service_dedicated.PairedControl._transition 关入口、核所有引擎身份，按实际接口调用 pause_generation 或 pause_scheduler，参数为 'wait', False。核暂停、运行与 has_work 排空，不能把仅收到 RPC 当成已排空。

| 阶段 | 写者与证据 | 拒绝或恢复 |
| --- | --- | --- |
| 准备 | service_snapshot_budget.inventory 按本进程物理区域计数，核单对象与每秩上限。 | 跨秩相同名字不能去重。任一超限先拒绝，早于写入。 |
| 安装 | WriteSet.install 先逐个 prepare，再逐个 install。PersistentOperands 检查原存储、派生尺度与版本。 | #2 改 INT8，不改尺度。#21 保留权重码，同步 BF16 与存在的 weight_scale_fp32。 |
| 执行 | QMM 对照同一地址与当前版本，记录真实消费者。 | 只有写后摘要变化，不能认定业务已读到。 |
| 清理 | WriteSet.restore 逆序遍历租约。对所改字段逐一比对原址、同步及 SHA256，复制部分验证对应摘要。 | 局部回滚不能插入临时集合通信。异常时保持隔离并保留原代。 |

### 为什么看到 1 GiB 仍会拒绝

历史 catalogue.py 的 snapshot_cap_bytes 有 1 GiB 声明。W10 的 WriteSet 实际受 service_snapshot_budget.py 约束。#2 每对象 32 MiB、每秩 128 MiB。#21 每对象 1 MiB、每秩 4 MiB。不能借大上限放宽小上限。

超限仅对获支持的终止路径显式 --allow-restart。RestartOperands 不持有完整在线逆变换。RESTART_REQUIRED 必须关流并重建。正常 clean 还要 reset_prefix_cache(False,False) 全 True 或明确禁用，reset_encoder_cache 全 None，最后 resume_scheduler 并复核空闲。

<a id="switch"></a>

## 09  第一层　命令筛选和现象配置

### 精准命令只核对已发现范围

b3_cli.parse 只允许注入动作携带目标条件。b3_registry 对 enable 翻译同类条件。target_filter.normalize 支持单层、逗号列表和闭区间。select 在完整路径中匹配唯一的 layers.N，再做区分大小写的 fnmatchcase。glob 要加引号，防止被 Shell 提前展开。

```bash
# 假定清单已把第 2 行绑定到 Muse W8 的 L0 单个 QKV，且有授权
dcat show weight.requant_bias
dcat inject weight.requant_bias --layers 0 --module-glob '*.self_attn.qkv_proj'
# 发一条基线同题请求，核对实际消费
dcat query weight.requant_bias
dcat clean weight.requant_bias
# 以下是独立下一代的完整范围示例，先核对实际 bound_paths
dcatpfi-registry enable norm.output_gain --layers 0-51 \
  --module-glob '*.self_attn.qk_norm'
# 发请求并核对查询，失败也要清理本代
dcatpfi-registry status norm.output_gain
dcatpfi-registry disable norm.output_gain
```

以上筛选必须符合当前实例。通用语法如 0,2-4。实际多点计划只命中一部分时返回 SERVICE_PARTIAL_SELECTION，零匹配为 B3_TARGET_FILTER_EMPTY。部分跨引擎域还要求完全相同的授权筛选。不要把过滤器当作重新规划器。

### 通用现象的两个参数写在哪里

```json
{"default":{"model":"acceptance","port":19869},
 "effects":{"effect.repeat":{"scope":"body","level":"medium"}}}
```

放在私有 HOME 的 .config/dcat/accuracy_injection_effects.json，模型别名和端口须与目标一致。通过 dcat list --effects 确认，再运行 dcat inject effect.repeat。支持 auto、body、generation 和 low、medium、high。诊断 NaN 固定 generation。

> W10 的 effect_client.route 对动作要求两个位置词。--scope 与 --level 并未注册为命令行开关。新包必须先查帮助或对应源码，不能照搬不存在的参数。

## 10  第二层　让同一归一化机理换读者

以下 JSON 均为原有整份清单内的局部变更。保留其余键和 18 个槽，禁止用片段覆盖整份 layer_roles。每次先核对同一模型上的真实模块。角色的 reader 与顶层 readers 中消费键要同步。

### 标准 Llama 从层前移到注意力后

```json
{"layer_roles":{"roles":{"norm":{
  "scope":"decoder","family":"decoder","path":"post_attention_layernorm",
  "adapters":["weighted_rms_norm"],"reader":"gate_up_proj.forward"
}}},"readers":{"read_normalized_query":"gate_up_proj.forward"}}
```

原始 standard_bf16 的路径是 input_layernorm，读者 qkv_proj.forward。新位置改由 MLP 投影首读。bindings/rms.validate_norm 核实模块身份、gamma、epsilon 和残差形状。切换后 #18 与 #30 仍是两类数学错误，先用一项完成基线。

### 另外两种已声明的 norm 绑定

```json
{"scope":"decoder","family":"attention","path":"self_attn.q_norm",
 "adapters":["weighted_q_norm"],"reader":"rotary_emb.forward"}
```

Qwen4 选择带权重的 Q 归一化。只展开 attention 层。read_normalized_query 也应指向 rotary_emb.forward，不能把 linear_attn 层纳入。

```json
{"scope":"decoder","family":"decoder","path":"self_attn.qk_norm",
 "adapters":["shared_qk_norm"],"reader":"attn.forward"}
```

Muse 共享无权重模块先 Q 后 K。按 [tokens×本地头数, head_dim] 核调用。TP4 的 8 个 Q 头和 1 个 KV 头使两次行数不同。首个 Q 结果送往注意力，后续 scale_query_by 保持原实现。顶层消费键改为 attn.forward。

> 把 Muse 的共享模块直接当作普通含 gamma 的 RMSNorm，或把 Q/K 两次调用都注入，均不符合第 18 行与第 30 行的 Q 分支。

## 11  第二层　门控、权重与矩阵输入

### 第 19 行　Qwen4 从词表归约改到路由归约

```json
{"layer_roles":{"roles":{"head_reduction":{
  "scope":"decoder","family":"decoder","path":"mlp",
  "adapters":["router_reduction"],"reader":"router._compute_routing"
}}},"readers":{"gather_vocab_shards":"router._compute_routing"}}
```

原始绑定为 language_model.lm_head、independent_head 与 logits_processor._gather_logits。派生后仍调用 lm_head.accumulation_precision。核对逆序部分积、路由实际实参以及后续派发和合并。不能用模型输出相同否决已发生的分数变化。

### 第 2 行　明确指向一个动态量化投影

```json
{"projection":{"weight_target":{"layer":3,"role":"attention_output"}}}
```

示例只用于带 weight_target 的 Dense W8 清单。Muse 的 qkv、attention_output、gate_up、down 分别映射到 self_attn.qkv_proj、self_attn.o_proj、mlp.gate_up_proj 和 mlp.down_proj。额外的 attention_gate 指向 output_gate_proj。零起始层号须属于对应 family，模块必须存在且分片布局合格。

仅 spec.mode=weight 使用该单点选择。#21 和普通多点投影仍会枚举自己的完整集合。W8 的 gate_up 可能直接超出单对象上限。新的派生清单也必须单独核预算。

### 第 39 行　保留 BF16 矩阵乘

```json
{"layer_roles":{"roles":{"matmul_inputs":{
  "scope":"decoder","family":"decoder","path":"self_attn.o_proj",
  "adapters":["bf16_gemm"],"reader":"linear"
}}},"readers":{"read_accumulated_product":"linear"}}
```

这是 Muse BF16 和标准 BF16 的形态。Qwen4 用 language_model.lm_head、head_gemm、logits_processor._gather_logits。V4.1 用 self_attn.wo_b、output_gemm、wo_b.all_reduce。两者的作用域分别为 model 与 decoder，不能省略切换对应的消费键。Dense 的 W8 QMM 不等价于 BF16 GEMM。

## 12  第二层　恢复索引与残差不能互换

### 从第 26 行切到第 8 行

在 Qwen4 派生副本中整体替换 residual_destination 这个角色对象。原对象的 family 不得残留到 runner 作用域。下面的字段组成了一对必须一起修改的声明。

```json
{"layer_roles":{"roles":{"residual_destination":{
  "scope":"runner","path":"pcp_manager","adapters":["pcp_restore"],
  "reader":"pcp.restore_hidden_states"
}}},"readers":{"read_attention_residual":"pcp.restore_hidden_states"}}
```

选择 pcp.restore_padding，MRv2、DP1×TP1、无 EP，增加下列原生参数。实际测试必须是单请求预填，存在真实可初始化的 padding 行。若只发解码请求，不能判入命中。

```text
--prefill-context-parallel-size 2 --no-enable-prefix-caching
```

切回 attention.destination_misdirect 时还原默认清单、常规并行参数与独立 permit。该项读取本层物理残差，不能在索引上替代。

```json
{"layer_roles":{"roles":{"residual_destination":{
  "scope":"decoder","family":"attention","path":"self_attn",
  "adapters":["hyper_connection"],"reader":"mlp_hyper_connection.combine_and_mix"
}}},"readers":{"read_attention_residual":"mlp_hyper_connection.combine_and_mix"}}
```

### 每次换点的四个检查

1. 在新目录复制当前模型的完整 JSON。保留旧版基线，按角色整体替换，核对对应的 readers 键，避免错误深合并。

2. 重新计算原始字节 SHA256，由独立审核的预期值做 model_manifest check。绑定新 model、model_sha256 和最小 permit。

3. 全组停注后重建实例，核对启动代、命令目录和实际路径。运行前用不匹配路径证明筛选会拒绝。

4. 取同题基线与注入读者，执行同代清理。恢复原清单也要重新启动和发现，不能只编辑运行中的文件。

## 13  第三层　新增一个 A5 融合分支

> 只有边界能够分别证明受损对象与首读，才可登记新分支。以下是接入审查顺序，不预设目标镜像已存在任何新算子。

### 步骤一　先写清可以证伪的读边

记录真实硬件、镜像、模型层族、执行方法、shape、stride、dtype、参数位置与关键字。采集 patch 前后的限定名和内存对象，画出写者最后一次生产与读者第一次读取的位置。若只能看到融合最终输出，保留 FUSED_SOURCE_UNEXPOSED，不能冒充内部精度机理。

### 步骤二　限制可接入的源码形态

在 bindings/interfaces.py 追加受审的 edge 或 Interface。signature 用 inspect.signature 绑定位置和关键字，review 检查函数 AST。缓存键含实现对象与 code，替换后重新核验。委派辅助方法也要核参。bindings/operators.py 的 resolve_operator 用调度器 schema 校验 overload、packet 或已证明包装器。缺少 .default 时不能仅凭函数名放行。

### 步骤三　接入执行和恢复

bindings/registry.py 用 BranchAdapter 指定 role、scope、reader、后缀、层族与名字。检查 registered 与 validate_rules。补适用清单、执行类、准入和真实读者。可复用 BranchSet 时，按 owner 身份加属性名去重，未消费分支仍报告 0。多秩先做 CPU 共识，失败时所有秩执行一致的退出路径。

### 步骤四　验证后才能开放

| 阶段 | 正例 | 反例 |
| --- | --- | --- |
| CPU | 两个候选只命中一个，读者记录一次，clean 还原方法。 | 签名错位、算子名伪装、读者缺失、部分挂载失败。 |
| 镜像 | 在每个受支持的镜像内查真实导入、覆写链和动态依赖。 | 删去动态模块必须触发打包门禁。融合不透明只关闭受影响项。 |
| 设备 | 每入口单独验证原生基线、改写、首读和还原。 | 一秩无本地行、超时、重试与局部回滚都应可解释。 |

新模型优先复用已存在的角色。新算子优先复用契约。真正新增数学错误才需要改变 Contract、公开映射、CFE 和证据分母。

## 14  为什么正式路径停在 Python 边界

### 以第 38 行逐步核对

早期动态库截获需要绑定 CANN、HCCL 和特定镜像的 ABI。框架的辅助 MAX、数据 SUM 和其他进程组可能共用底层符号。只按符号截获会丢失对应的层、请求与真实消费者，还可能让不同秩执行不同次数的通信。

1. service_tp_sum.TPSum.attach 包装目标 device_communicator.all_reduce。projection 和 line 确认目标线程、行并行投影与线性调用重叠。Dense 在 bindings/decoder.Decoder.reduce 另有执行入口。

2. service_tp_operand.prepare 要求连续二维 BF16，按本地 [rows,width] 处理并限制元素数。将原始值复制到 CPU，按 FP32 除法与最近偶数舍入完成 INT8 往返。按 int16 视图核改变数量，私有发送副本必须地址不同且摘要相同。

3. decide 通过 CPU 组交换有效性、步骤与计划证据。合法时仅调用一次原生求和。TPSum.collective 继续核发送和返回摘要、原件未改及后继读取。若分支不适用，所有参与者都须知晓退出决定。

4. 本地参考的位模式可比，不能外推为框架通信内核和历史实验逐指令等价。int8_all_reduce 的尺度 MAX 和内部量化数据不是独立目标。若无法确认唯一业务入口，保持分支不可用。

### 异常结局决定是否可以放行

| 可观测状态 | 行动 |
| --- | --- |
| 未调用且可安全回退 | 保留拒绝码并执行一次原生调用，验证其他秩执行同一协议。 |
| 原生已经返回 | 复用结果。禁止为补计数再次进入集合通信。 |
| 某秩超时或原生抛错 | 结果未知时停止该代、隔离并检查成员。不能用一次新 SUM 补偿上次不确定的 SUM。 |

> Python 边界减少对跨镜像 ABI 的依赖。它不能保证永无通信死锁，也不能代替核内诊断或独立 HCCL 故障。

<a id="effects-index"></a>

## 15  通用现象的八个入口

> 通用现象共用请求行和采样位置，不占精准线 18 Role 和五档保真度。表内的路径均从 dcatpfi_tools/ 起算。前七项可调 scope 与 level。

| 公开名 | 实现与保护 | 实现文件和定义起始行 |
| --- | --- | --- |
| effect.repeat | 放大最近可延续片段的分数。高档按分差留余量。 | [`effect_distribution.py:320`](../dcatpfi_tools/effect_distribution.py#L320)  Distribution._repeat_id<br>[`effect_distribution.py:345`](../dcatpfi_tools/effect_distribution.py#L345)  Distribution._ranked |
| effect.garbled | 压平靠前的可用内容分数，加有界噪声。保留非法词掩码。 | [`effect_distribution.py:433`](../dcatpfi_tools/effect_distribution.py#L433)  Distribution.apply<br>[`effect_distribution.py:240`](../dcatpfi_tools/effect_distribution.py#L240)  _noise |
| effect.rare_char | 在当前词表筛查生僻汉字及合法双词元组合。 | [`effect_distribution.py:126`](../dcatpfi_tools/effect_distribution.py#L126)  han_tokens<br>[`effect_distribution.py:332`](../dcatpfi_tools/effect_distribution.py#L332)  Distribution._supplement |
| effect.output_degrade | 按行选择高概率竞争词，调整前四名。 | [`effect_distribution.py:405`](../dcatpfi_tools/effect_distribution.py#L405)  Distribution._degrade |
| effect.script_mix | 在正文中增加日文假名候选。 | [`effect_channels.py:24`](../dcatpfi_tools/effect_channels.py#L24)  script_of<br>[`effect_distribution.py:345`](../dcatpfi_tools/effect_distribution.py#L345)  Distribution._ranked |
| effect.script_mix.hangul | 用韩文字母池，保持 UTF-8 边界与近期去重。 | [`effect_channels.py:24`](../dcatpfi_tools/effect_channels.py#L24)  script_of<br>[`effect_distribution.py:345`](../dcatpfi_tools/effect_distribution.py#L345)  Distribution._ranked |
| effect.script_mix.cyrillic | 用西里尔字母池，禁止由非目标字符拼接。 | [`effect_channels.py:24`](../dcatpfi_tools/effect_channels.py#L24)  script_of<br>[`effect_distribution.py:345`](../dcatpfi_tools/effect_distribution.py#L345)  Distribution._ranked |
| effect.nan | 每个合格行只将最高的可用有限值换为 NaN，逐行核前后数量。 | [`effect_nan.py:22`](../dcatpfi_tools/effect_nan.py#L22)  NanOperand.prepare<br>[`effect_nan.py:167`](../dcatpfi_tools/effect_nan.py#L167)  NanSampling.call |

### 每项的默认位置与可切换边界

Qwen4、Muse 两种精度和普通 Llama 在 MRv2 常规或线性验证时，有限操作默认放在目标 apply_sampling_params 之前。V4.1 的 MRv2 也走此处，MRv1 普通采样改用 sample。由 RuntimeBridge 依据实参识别，不按模型名选路。

七项共享 effect_sampling.Sampling._sample / _target_call。切换的是正文策略、词池和力度，不可指向隐藏层。NaN 使用独立的非投机原生采样边界，禁止和有限操作混用。

<a id="positions"></a>

## 16  如何读实现索引

后续逐行列出 31 个在线主行，共 36 个操作槽位。两个变体用 ①、② 对齐对应命令、表格与源码。其余 10 行单列，避免把无公开命令的项目写成可运行示例。

### 使用路径还原真实对象

源码文件从 fault_injection/b3/ 起算。例如 bindings/decoder.py 指向 fault_injection/b3/bindings/decoder.py。路径后的数字来自开发树 Python AST。实际调查时优先按函数与包版本定位。

| 缩写 | 解码器根及适用范围 |
| --- | --- |
| Qwen4 | language_model.model.layers.N。W4A8 完整权重，分支含独立 PCP2 派生清单。 |
| Muse W8 / BF | model.layers.N。两种精度均为 52 层清单。表中物理入口来自原始清单，W6 采用四层缩模。 |
| V4.1 | language_model.model.layers.N。以 MRv1 清单为默认，视觉读边仅举清单位置。MRv2 按实际分派核对。 |
| Llama BF / W8 | model.layers.N。W8 examples 下的两份四层标准清单。逐项列出 19 和 27 个实测入口。 |

### 投影角色的物理路径

Muse 五族为 self_attn.qkv_proj、self_attn.output_gate_proj、self_attn.o_proj、mlp.gate_up_proj、mlp.down_proj。Llama 四族去掉 output_gate_proj。weight_target 单点仅用于第 2 行。QSA 伴随的 indexer.index_qk_proj 及融合第四片必须核对分派。

若表内写 sampler、lm_head、pcp_manager 或视觉路径，分别按 runner 或模型根解释，不能添加解码层前缀。表内角色读者是契约名。实际绑定层号、逐秩命中和读回记录可在配套架构说明书同号条目中交叉核对。

> 在 W6 的 V4.1 语言缩模中，视觉第 20 图像与第 32 行仅有镜像和 CPU 核验。W9 的多 DP、MRv2 与 W4A8 按新窗口计数。

| 主行 | 公开名与变体 | 宿主短名 | 定位 |
| --- | --- | --- | --- |
| [#1](#row-1) | 无运行时命令 | — | 离线或范围外 |
| [#2](#row-2) | weight.requant_bias | pfi_weight_rq_bias | projection |
| [#3](#row-3) | activation.swiglu_precision | pfi_activation_swigl_614edeaf | shared_gate |
| [#4](#row-4) | 无运行时命令 | — | 离线或范围外 |
| [#5](#row-5) | 无运行时命令 | — | 离线或范围外 |
| [#6](#row-6) | rope.position_clip | pfi_rope_position_clip | rotary |
| [#7](#row-7) | mlp.contribution_loss | pfi_mlp_contribution_loss | mlp_output |
| [#7](#row-7) | moe.expert_overflow | pfi_moe_expert_overflow | expert_capacity |
| [#8](#row-8) | pcp.restore_padding | pfi_pcp_restore_padding | residual_destination |
| [#9](#row-9) | quant.saturation | pfi_quant_saturation | projection |
| [#10](#row-10) | quant.batch_scale_crowding | pfi_quant_batch_scal_8de01d8b | projection |
| [#10](#row-10) | quant.scale_overestimate | pfi_quant_scale_overestimate | projection |
| [#11](#row-11) | quant.activation_requant | pfi_quant_activation_requant | projection |
| [#12](#row-12) | lm_head.vocabulary_collapse | pfi_lm_head_vocabula_b585f578 | vocabulary |
| [#13](#row-13) | moe.router_round | pfi_moe_router_round | expert_routing |
| [#14](#row-14) | kv.key_quant.int4.token_post | pfi_kv_key_quant_int4_8e7b7d | main_cache |
| [#15](#row-15) | attention.alias_write_loss | pfi_attn_alias_write_loss | alias |
| [#16](#row-16) | vision.compute_precision | pfi_vision_compute_precision | image_patches |
| [#17](#row-17) | vision.spatial_padding | pfi_vision_spatial_padding | image_patches |
| [#18](#row-18) | norm.output_gain | pfi_norm_output_gain | norm |
| [#19](#row-19) | lm_head.accumulation_precision | pfi_lm_head_accumula_be1655f3 | head_reduction |
| [#20](#row-20) | projection.input_buffer_swap | pfi_proj_in_buffer_swap | projection |
| [#20](#row-20) | vision.image_previous | pfi_vision_image_previous | image_patches |
| [#21](#row-21) | weight.scale_corruption | pfi_weight_scale_corruption | projection |
| [#22](#row-22) | rope.position_row_swap | pfi_rope_position_row_swap | rotary |
| [#23](#row-23) | projection.nonfinite | pfi_projection_nonfinite | projection_output |
| [#24](#row-24) | sampling.repeat_counter / sampling.exponential_noise | pfi_sampling_repeat_counter | sampler |
| [#25](#row-25) | 无运行时命令 | — | 离线或范围外 |
| [#26](#row-26) | attention.destination_misdirect | pfi_attention_destin_fdc252f5 | residual_destination |
| [#27](#row-27) | 无运行时命令 | — | 离线或范围外 |
| [#28](#row-28) | attention.denominator_proxy | pfi_attn_denom_proxy | attention_key_mass |
| [#29](#row-29) | 无运行时命令 | — | 离线或范围外 |
| [#30](#row-30) | norm.variance_over | pfi_norm_variance_over | norm |
| [#30](#row-30) | norm.variance_under | pfi_norm_variance_under | norm |
| [#31](#row-31) | quant.previous_token_scale | pfi_quant_previous_t_61a16aae | projection |
| [#31](#row-31) | quant.scale_transfer_corruption | pfi_quant_scale_tran_3e4f6207 | projection |
| [#32](#row-32) | vision.input_quant | pfi_vision_input_quant | image_patches |
| [#33](#row-33) | 无运行时命令 | — | 离线或范围外 |
| [#34](#row-34) | 无运行时命令 | — | 离线或范围外 |
| [#35](#row-35) | 无运行时命令 | — | 离线或范围外 |
| [#36](#row-36) | 无运行时命令 | — | 离线或范围外 |
| [#37](#row-37) | quant.rounding_bias | pfi_quant_rounding_bias | projection |
| [#38](#row-38) | comm.allreduce_quant.entry | pfi_comm_allreduce_q_fbda6ca2 | tp_local_quant_sum |
| [#39](#row-39) | matmul.accumulation_range | pfi_matmul_accumulation_range | matmul_inputs |
| [#40](#row-40) | kv.misdirect.in_block | pfi_kv_misdirect_in_block | main_cache |
| [#41](#row-41) | kv.tail_corruption | pfi_kv_tail_corrupt | main_cache |

<a id="row-2"></a>

## #2  持久整数权重偏移

> 批次 1    /    原机理一致    /    数值编码与重量化

`weight.requant_bias`     Role  `projection`

权重码整体偏移会影响该投影的每次前向。Qwen4 主模型虽为 W4A8，默认样例指向审核过的 W8 投影。

排空后对目标整数权重原址写入 W′ = clamp(W + 96, −128, 127)，保持 weight_scale。读取 QMM 实参时核对同一存储。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | L0.self_attn.qkv_proj | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | L0.self_attn.qkv_proj | npu_quant_matmul |

### 实现位置和允许的切换

[`service_projection.py:179`](../fault_injection/b3/service_projection.py#L179)  PersistentOperands.install   /   [`bindings/projections.py:67`](../fault_injection/b3/bindings/projections.py#L67)  WriteSet.install   /   [`bindings/linear.py:106`](../fault_injection/b3/bindings/linear.py#L106)  projection_set

Dense W8 可改 weight_target 的层与角色。Qwen4 和 V4.1 沿各自受审整数投影，禁止把 W4 打包码当 INT8。

验收　单对象 32 MiB、每秩合计 128 MiB。核对写后摘要变化、还原摘要等于写前及地址未变。Muse gate_up_proj 每秩 126.75 MiB，已超过单对象上限。

<a id="row-3"></a>

## #3  SwiGLU 门控精度损失

> 批次 5a    /    算子边界等价近似    /    操作数精度损失

`activation.swiglu_precision`     Role  `shared_gate`

门控分量精度降低会改变非线性开度，随后与未变的 Up 分量相乘。

对有效行的 Gate 私有副本向零截断至 1 位有效二进制位，计算 SiLU(Gate′) × Up。Muse 走稠密 MLP，另外两类架构走共享专家。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | mlp.shared_expert | npu_swiglu |
| Muse W8 | mlp.act_fn | SiluAndMul.forward |
| Muse BF | mlp.act_fn | SiluAndMul.forward |
| V4.1 | mlp.shared_experts | npu_dequant_swiglu_quant |
| Llama BF | mlp.act_fn | SiluAndMul.forward |
| Llama W8 | mlp.act_fn | SiluAndMul.forward |

### 实现位置和允许的切换

[`service_gate_ops.py:24`](../fault_injection/b3/service_gate_ops.py#L24)  reduce_gate   /   [`service_gate_call.py:128`](../fault_injection/b3/service_gate_call.py#L128)  GateCall.activation   /   [`bindings/decoder.py:148`](../fault_injection/b3/bindings/decoder.py#L148)  Decoder.gate

按结构在共享专家 SwiGLU 与 Dense act_fn 间选。只降 Gate 精度，Up 是对照。

验收　核对 Up、填充行和原存储保持，真实激活算子只读一次替换值。退出后释放临时输入并撤钩。

<a id="row-6"></a>

## #6  旋转位置超过上限后截断

> 批次 2    /    原机理一致    /    索引与映射错误

`rope.position_clip`     Role  `rotary`

长上下文中的多个词元错误地读取同一个旋转角。

在旋转调用前令 p′ = min(p, 4095)。仅 p ≥ 4096 改变。W6 的 Qwen4 长输入为 4,102 token。Muse 完整清单仅 39 个滑窗层带旋转，Micro4 仅前三层。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.rotary_emb | _forward_prepared |
| Muse W8 | self_attn.rotary_emb | attn.forward |
| Muse BF | self_attn.rotary_emb | attn.forward |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | self_attn.rotary_emb | attn.forward |
| Llama W8 | self_attn.rotary_emb | attn.forward |

### 实现位置和允许的切换

[`service_position_ops.py:47`](../fault_injection/b3/service_position_ops.py#L47)  rotary_operand   /   [`bindings/decoder.py:138`](../fault_injection/b3/bindings/decoder.py#L138)  Decoder.rope

按层族切到 indexed_rope、sliding_rope、standard_rope 或 MLA 旋转读边。不能在 NoPE 层模拟截断。

验收　以 4095 和 4096 为相邻对照。检查逻辑位置和 cos_sin_cache 原件不变，线性注意力和全局 NoPE 层跳过。用完私有索引即释放。

<a id="row-7"></a>

## #7  MLP 贡献丢失与专家容量溢出

> 批次 4    /    算子边界等价近似    /    专家与路由错误

① `mlp.contribution_loss`     Role  `mlp_output`

② `moe.expert_overflow`     Role  `expert_capacity`

分支一丢掉特定位置的整行 MLP 贡献。分支二只丢弃最热专家的超额贡献。

① 残差合并前，将有效绝对位置 p mod 2 = 0 的 MLP 输出置零。② 按真实派发域去重，最热专家并列取最小编号，容量 C = ceil(有效路由数 / 专家数)。仅在合并时把它的超额权重清零，不重归一化。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | ① mlp<br>② mlp.experts.routed_experts | ① attn_hyper_connection<br>② npu_moe_token_unpermute |
| Muse W8 | ① post_feedforward_layernorm<br>② 不适用 | ① residual.add<br>② — |
| Muse BF | ① post_feedforward_layernorm<br>② 不适用 | ① residual.add<br>② — |
| V4.1 | ① mlp<br>② mlp.experts.routed_experts | ① npu_hc_post<br>② npu_moe_token_unpermute |
| Llama BF | ① mlp<br>② 未列入该夹具 | ① next_norm.add<br>② — |
| Llama W8 | ① mlp<br>② 未列入该夹具 | ① next_norm.add<br>② — |

### 实现位置和允许的切换

① [`service_mlp.py:143`](../fault_injection/b3/service_mlp.py#L143)  MLPOperand.producer   /   [`bindings/decoder.py:193`](../fault_injection/b3/bindings/decoder.py#L193)  Decoder.post   /   [`bindings/rms.py:122`](../fault_injection/b3/bindings/rms.py#L122)  CarriedResidual.read_mlp

① 沿 MLP 到超连接、标准残差或下一层归一化。② 容量只在已证明槽位顺序的合并端清零，不能挪到路由前。

② [`service_dispatch_ops.py:97`](../fault_injection/b3/service_dispatch_ops.py#L97)  overflow_weights   /   [`service_moe_call.py:350`](../fault_injection/b3/service_moe_call.py#L350)  Forward.weighted   /   [`bindings/combine.py:95`](../fault_injection/b3/bindings/combine.py#L95)  private_combine

AllGather、AllToAllV 与 MC2 分别核有效行和逆排列。W12 在 FusedMC2 的路由选择与 fused_experts 首读处核验 #13。反排列槽不可见时仅 #7b 返回 FUSED_SOURCE_UNEXPOSED。

验收　保留残差和共享专家。逐次核对派发顺序及空载秩代算的远端贡献。合并返回后释放副本。Dense 只适用①。

<a id="row-8"></a>

## #8  PCP2 恢复索引错读填充行

> 批次 5b    /    原机理一致    /    索引与映射错误

`pcp.restore_padding`     Role  `residual_destination`

预填分块汇聚后，末个有效位置读到已初始化的 padding 行。

仅 Qwen4 的独立清单启用 TP1×PCP2。真实汇聚后复制恢复索引和缓冲。84 行中有 81 行有效时，把索引 80 的源行从 38 改为 39。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | pcp_manager | pcp.restore_hidden_states |
| Muse W8 | 无 PCP2 审核 | — |
| Muse BF | 无 PCP2 审核 | — |
| V4.1 | 无 PCP2 审核 | — |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`bindings/pcp.py:101`](../fault_injection/b3/bindings/pcp.py#L101)  PCP.restore   /   [`bindings/pcp.py:23`](../fault_injection/b3/bindings/pcp.py#L23)  redirect   /   [`service_restore_index.py:59`](../fault_injection/b3/service_restore_index.py#L59)  substitute_index

Qwen4 专用 TP1×PCP2 清单。切回第 26 行必须恢复解码器残差绑定，不能同名互换。

验收　只接收单请求、真实存在填充的预填。保留原索引并在读后逐位核验。无填充跳过，缺少恢复读边则 blocked。

<a id="row-9"></a>

## #9  重量化饱和

> 批次 1    /    算子边界等价近似    /    数值编码与重量化

`quant.saturation`     Role  `projection`

激活步长偏小，正常值挤到整数边界。

在动态量化后按 s′ = s / 256 和 q′ = sat8(round(x / s′)) 重编码。真实量化矩阵乘接收新码与新尺度。QSA 分离路径的共享输入只改一次，主投影和索引投影分别核读。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm   /   [`service_qsa_production.py:99`](../fault_injection/b3/service_qsa_production.py#L99)  QsaProduction.qmm

可选受审独立 DQ，或 QSA 共用输入。分离和第四片融合分别核对实参，禁重复改码。

验收　核对饱和比例、有效前缀和实际读者。保留原激活、权重及 padding，清理时移除包装。dp10 另验跨引擎路径。

<a id="row-10"></a>

## #10  批次尺度拥挤与单行尺度高估

> 批次 1    /    算子边界等价近似    /    数值编码与重量化

① `quant.batch_scale_crowding`     Role  `projection`

② `quant.scale_overestimate`     Role  `projection`

同批峰值会挤压小幅值行的分辨率。单行高估也会让细节归零。

① 取当步全部有效行的最大绝对值除以 127，所有行共用该尺度。单行跳过。② 令 s′ = 64s。两个变体都重算 q′ = sat8(round(x / s′))，再一起传入 q′ 和 s′。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

① [`quant_squeeze.py:68`](../fault_injection/b3/quant_squeeze.py#L68)  shared_codes   /   [`quant_squeeze.py:110`](../fault_injection/b3/quant_squeeze.py#L110)  transform   /   [`quant_squeeze_join.py:10`](../fault_injection/b3/quant_squeeze_join.py#L10)  local_spans

① 只在同一步的有效行间共享峰值。② 仅在同一投影读者处增大行尺度，二者互为对照。

② [`quant_squeeze.py:79`](../fault_injection/b3/quant_squeeze.py#L79)  _encode   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

W8 动态量化路径。静态权重尺度另见第 21 行。

验收　核实原码未直接配给放大尺度。对比大小幅值两行和单行反例，回收私有实参并移除读边。

<a id="row-11"></a>

## #11  激活编码与尺度失配

> 批次 1    /    算子边界等价近似    /    数值编码与重量化

`quant.activation_requant`     Role  `projection`

激活编码前放大了输入，反量化仍使用旧尺度。

在目标读边计算 q′ = sat8(round(256x / s))，仅把 (q′, s) 交给真实 QMM。与 #9 的区别在于该算子仍收到原尺度。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm   /   [`bindings/projections.py:246`](../fault_injection/b3/bindings/projections.py#L246)  Projections.product

只在实际读 activation code 的 QMM 前换码。不能把改动落到 weight_scale。

验收　核对旁路读者、原始激活和源尺度未改，清理私有输入并撤销绑定。

<a id="row-12"></a>

## #12  词表权重坍塌

> 批次 5a    /    算子边界等价近似    /    数值编码与重量化

`lm_head.vocabulary_collapse`     Role  `vocabulary`

相邻词向量在粗量化网格上重合，候选得分趋同。

默认选词元 10、11、12。持有分片的秩按特征均值居中，步长放大 256 倍，执行有符号 INT8 重编码和反量化并原址写回。核对线性层与跨卡汇聚。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | language_model.lm_head | torch.nn.functional.linear |
| Muse W8 | lm_head | lm_head.apply |
| Muse BF | lm_head | lm_head.apply |
| V4.1 | language_model.lm_head | torch.nn.functional.linear |
| Llama BF | lm_head | lm_head.apply |
| Llama W8 | lm_head | lm_head.apply |

### 实现位置和允许的切换

[`service_vocabulary_ops.py:94`](../fault_injection/b3/service_vocabulary_ops.py#L94)  VocabularyPatch.install   /   [`service_vocabulary_ops.py:116`](../fault_injection/b3/service_vocabulary_ops.py#L116)  VocabularyPatch.restore   /   [`bindings/outputs.py:109`](../fault_injection/b3/bindings/outputs.py#L109)  Outputs.head

模型级独立词表头。只有归属该词表行的秩写入。排查嵌入权重别名，不能改成中间层。

验收　非属主秩零写入。局部快照上限 1 MiB。检查原址、形状与字节 SHA256，不以张量版本计数代替字节校验。

<a id="row-13"></a>

## #13  专家路由分数舍入

> 批次 4    /    算子边界等价近似    /    专家与路由错误

`moe.router_round`     Role  `expert_routing`

分数靠近时，粗舍入会导致并列或改变选择集合。

只处理有真实分数读者的非哈希层。逐行取 d = max(abs(score)) / 3，在原生 TopK 选择前将分数变为 round(score / d) × d。记录原集合、派发和合并。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | mlp.experts.routed_experts | npu_moe_token_unpermute |
| Muse W8 | 不适用 | — |
| Muse BF | 不适用 | — |
| V4.1 | mlp.experts.routed_experts | npu_moe_token_unpermute |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_dispatch_ops.py:15`](../fault_injection/b3/service_dispatch_ops.py#L15)  quantize_scores   /   [`service_moe_call.py:158`](../fault_injection/b3/service_moe_call.py#L158)  Forward.gate   /   [`service_moe_call.py:163`](../fault_injection/b3/service_moe_call.py#L163)  Forward.linear

外部 gate 或内部线性真正产分后舍入，核对 TopK 的分数输入。纯哈希或无分数读者拒绝。

验收　核对选择器实参和真实反排列。TopK 不变也要如实记录。归还分数副本、释放分支并撤钩。

<a id="row-14"></a>

## #14  旋转后的 K 缓存精度损失

> 批次 3    /    原机理一致    /    操作数精度损失

`kv.key_quant.int4.token_post`     Role  `main_cache`

已发布的键向量失真，后续注意力按错误的键计算分数。

写后读前对新解码槽逐 token 做对称 INT4 往返，量化步长再缩至 1/16，写回 BF16。V4.1 只改 SWA 联合行末尾 64 维旋转区。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn | generic_block_sparse_attention |
| Muse W8 | self_attn | attn.impl.forward |
| Muse BF | self_attn | attn.impl.forward |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | self_attn | attn.impl.forward |
| Llama W8 | self_attn | attn.impl.forward |

### 实现位置和允许的切换

[`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`bindings/paged.py:278`](../fault_injection/b3/bindings/paged.py#L278)  Paged.published   /   [`service_qsa_cache.py:241`](../fault_injection/b3/service_qsa_cache.py#L241)  QsaCache.read   /   [`service_swa_write.py:130`](../fault_injection/b3/service_swa_write.py#L130)  JointWrite.route_joint

标准分页、QSA 主池和 SWA 联合池各自定位旋转 K。索引池及非旋转部分不动。

验收　标准分页要求单请求、单有效解码词元。核对物理槽、复制组与真实读者，读后原址恢复，停注按启用状态重置前缀缓存。保护非旋转区。

<a id="row-15"></a>

## #15  状态别名写入丢失

> 批次 3    /    原机理一致    /    存储别名错误

`attention.alias_write_loss`     Role  `alias`

实际写者更新了临时副本，持久状态保留了旧值。

先完成原生解码预热，再把目标引用指向已初始化的私有克隆。写者执行一次，验证副本发生变化、原槽仍是旧值。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | linear_attn | causal_conv1d_update |
| Muse W8 | 不适用 | — |
| Muse BF | 不适用 | — |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_gdn.py:287`](../fault_injection/b3/service_gdn.py#L287)  Q4Alias.update   /   [`service_v41_alias.py:90`](../fault_injection/b3/service_v41_alias.py#L90)  AliasReader.scatter   /   [`service_alias.py:77`](../fault_injection/b3/service_alias.py#L77)  private_window

选择 GDN 状态更新或 MLA 的已审别名写者，必须先有旧状态。普通 Dense attention 无此角色。

验收　核对后续状态读取，排空并失效相关缓存。Muse 没有对应递归或联合状态，不能借普通分页槽替代。

<a id="row-16"></a>

## #16  视觉卷积操作数精度下降

> 批次 5c    /    算子边界等价近似    /    操作数精度损失

`vision.compute_precision`     Role  `image_patches`

视觉塔首层卷积输入、权重与偏置精度损失。

在真实 Conv3d 调用中把三种私有操作数转成 FP16，截去 10 位尾数小数，执行卷积后转回原类型。W6 用 224×224 PNG 走真实视觉路径。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add |
| Muse W8 | 不适用 | — |
| Muse BF | 不适用 | — |
| V4.1 | 不适用 | — |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_visual_ops.py:47`](../fault_injection/b3/service_visual_ops.py#L47)  patch_operands   /   [`service_visual.py:92`](../fault_injection/b3/service_visual.py#L92)  Visual.project   /   [`service_visual.py:99`](../fault_injection/b3/service_visual.py#L99)  Visual.read

仅已登记的 Conv3d 操作数。线性视觉塔只复用第 20 图像或第 32 行。

验收　检查卷积输出和位置加法，持久权重保持。排空并重置编码器和前缀缓存。无偏置 Linear 不满足卷积几何。

<a id="row-17"></a>

## #17  卷积空间补边错位

> 批次 5c    /    算子边界等价近似    /    计算几何参数错误

`vision.spatial_padding`     Role  `image_patches`

空间边界参数错误使图像特征平移并引入零值。

在 Conv3d 输入顶部和左侧各补 15 个零，保持时间步幅和输出网格尺寸。核对位置加法和后续 blocks.0.norm1。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add |
| Muse W8 | 不适用 | — |
| Muse BF | 不适用 | — |
| V4.1 | 不适用 | — |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_visual_ops.py:47`](../fault_injection/b3/service_visual_ops.py#L47)  patch_operands   /   [`service_visual.py:104`](../fault_injection/b3/service_visual.py#L104)  Visual.encode

仅卷积空间补边，保留时间及图块布局。不能只改线性投影输出。

验收　不改变原模块参数，归还输入并重置编码器及前缀缓存。仅认可已核验的卷积几何。

<a id="row-18"></a>

## #18  归一化输出增益异常

> 批次 2    /    原机理一致    /    归一化计算错误

`norm.output_gain`     Role  `norm`

RMSNorm 或 Q-Norm 的输出增益传参错误，改变下游输入幅值。

正常归一化后将有效行私有输出改成 y′ = 256y。Muse 的共享无权重 qk_norm 先处理 Q，再处理 K，按调用次序与形状只替换 Q。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.q_norm | rotary_emb.forward |
| Muse W8 | self_attn.qk_norm | attn.forward |
| Muse BF | self_attn.qk_norm | attn.forward |
| V4.1 | input_layernorm | dsa_v41_forward |
| Llama BF | input_layernorm | qkv_proj.forward |
| Llama W8 | input_layernorm | qkv_proj.forward |

### 实现位置和允许的切换

[`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/decoder.py:32`](../fault_injection/b3/bindings/decoder.py#L32)  shared_norm   /   [`bindings/rms.py:82`](../fault_injection/b3/bindings/rms.py#L82)  CarriedResidual.weighted

标准带权重输入或注意力后 RMSNorm，Qwen4 加权 Q，Muse 共享 Q/K 的 Q 次。各自更换 reader。

验收　用 K、残差、原权重和 padding 作保持量。验证下一算子实际读取增益结果。调用后释放副本，停注撤钩。

<a id="row-19"></a>

## #19  矩阵乘部分积累加顺序改变

> 批次 5a    /    算子边界等价近似    /    归约与分区错误

`lm_head.accumulation_precision`     Role  `head_reduction`

BF16 加法不满足结合律，同一批部分积用不同顺序求和会得到不同结果。

沿 K 维等分 32 段，复用同组部分积，逆序串行 BF16 累加。对照正序、二分树和原 GEMM。默认交给词表汇聚，Qwen4 派生门控清单交给 router._compute_routing。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | language_model.lm_head（默认） | logits_processor._gather_logits |
| Muse W8 | lm_head | logits_processor._gather_logits |
| Muse BF | lm_head | logits_processor._gather_logits |
| V4.1 | language_model.lm_head | logits_processor._gather_logits |
| Llama BF | lm_head | logits_processor._gather_logits |
| Llama W8 | lm_head | logits_processor._gather_logits |

### 实现位置和允许的切换

[`service_reduction_ops.py:29`](../fault_injection/b3/service_reduction_ops.py#L29)  reduce_vocab   /   [`service_reduction.py:99`](../fault_injection/b3/service_reduction.py#L99)  OrderBinding.read   /   [`bindings/outputs.py:135`](../fault_injection/b3/bindings/outputs.py#L135)  Outputs.gather

Qwen4 可切 mlp 的 router_reduction，首读改为 router._compute_routing。多层实际命中须分项复核。

验收　核验 order_deltas，保持输入及权重。q960 两入口各 83 行有差，TopK 分别变化 28、30 行，最终文本均未变。移除归约包装。

<a id="row-20"></a>

## #20  文本行或图像补丁错用前驱

> 批次 1 / 5c    /    算子边界等价近似    /    输入来源错误

① `projection.input_buffer_swap`     Role  `projection`

② `vision.image_previous`     Role  `image_patches`

双缓冲或步进错误使当前输入误用前一个位置。

① 同一请求的连续有效区间长度至少为 2 时，用倒数第二行替换末行。② 每幅图独立定位，在同一图块内用上一补丁替换末补丁。两者都使用私有副本。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | ① self_attn.qkv_proj<br>② visual.patch_embed.proj | ① npu_quant_matmul<br>② visual.position_add |
| Muse W8 | ① 5 族动态投影<br>② vision_encoder.conv1_linear | ① npu_quant_matmul<br>② ln_pre |
| Muse BF | ① 5 族 BF16 投影<br>② vision_encoder.conv1_linear | ① linear<br>② ln_pre |
| V4.1 | ① self_attn.indexer.wq_b<br>② vision.patch_embed.proj | ① npu_quant_matmul<br>② vision.blocks.0.norm1 |
| Llama BF | ① 4 族线性投影<br>② 未列入该夹具 | ① linear<br>② — |
| Llama W8 | ① 4 族线性投影<br>② 未列入该夹具 | ① npu_quant_matmul<br>② — |

### 实现位置和允许的切换

① [`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`bindings/projections.py:95`](../fault_injection/b3/bindings/projections.py#L95)  private_previous   /   [`bindings/projections.py:171`](../fault_injection/b3/bindings/projections.py#L171)  Projections.linear_apply

① 请求内前驱。BF16 用私有连续副本，W8 核对码和行尺度。② 同图内前驱，不能跨图。

② [`service_visual_ops.py:35`](../fault_injection/b3/service_visual_ops.py#L35)  previous_patches   /   [`service_visual.py:65`](../fault_injection/b3/service_visual.py#L65)  Visual.images   /   [`bindings/outputs.py:164`](../fault_injection/b3/bindings/outputs.py#L164)  Outputs.patch

可选卷积或已审线性视觉塔。第一个图块保留，同波多图按独立范围绑定。

验收　单行和跨请求边界跳过。BF16 保留门控、残差和原输入。图像路径按同波真实图像配对，读后释放副本并失效编码器缓存。

<a id="row-21"></a>

## #21  持久权重尺度损坏

> 批次 1    /    原机理一致    /    尺度损坏与传递错误

`weight.scale_corruption`     Role  `projection`

权重码保持不变，受污染的尺度会让反量化幅值失真。

同步修改 BF16 weight_scale 及派生 FP32 weight_scale_fp32，按原最大绝对值的 64 倍写入。逐投影核实两种实际读者。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

[`service_projection.py:115`](../fault_injection/b3/service_projection.py#L115)  PersistentOperands.operands   /   [`service_projection.py:234`](../fault_injection/b3/service_projection.py#L234)  PersistentOperands.restore   /   [`bindings/projections.py:78`](../fault_injection/b3/bindings/projections.py#L78)  WriteSet.restore

申请受审集合中的全部尺度和实际 FP32 副本。不能借 weight_target 把多点清单截短。

验收　每对象 1 MiB、每秩合计 4 MiB。Muse 四层 20 投影共 40 张量，每秩 903,168 字节。两类尺度逐位还原。20 层隔离例每秩 4,515,840 字节，超限须另行批准并重建。

<a id="row-22"></a>

## #22  位置编码读取前一行

> 批次 2    /    原机理一致    /    索引与映射错误

`rope.position_row_swap`     Role  `rotary`

索引偏移导致下一步沿用上一位置的旋转角。

对实际旋转层的有效位置使用 p′ = max(p − 1, 0)，保留原位置张量与旋转表。仅变更此读者所见索引。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.rotary_emb | _forward_prepared |
| Muse W8 | self_attn.rotary_emb | attn.forward |
| Muse BF | self_attn.rotary_emb | attn.forward |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | self_attn.rotary_emb | attn.forward |
| Llama W8 | self_attn.rotary_emb | attn.forward |

### 实现位置和允许的切换

[`service_position_ops.py:47`](../fault_injection/b3/service_position_ops.py#L47)  rotary_operand   /   [`bindings/decoder.py:138`](../fault_injection/b3/bindings/decoder.py#L138)  Decoder.rope

同第 6 行旋转位置源。前驱是位置值的前一格，不是上一请求或上一物理槽。

验收　位置 0 保持，位置 1 读 0。验证全局 NoPE 层未进入该路径，调用后释放私有索引。

<a id="row-23"></a>

## #23  投影结果出现正无穷

> 批次 5a    /    输出效果代理    /    中间精度与溢出

`projection.nonfinite`     Role  `projection_output`

中间溢出可传播到词表汇聚、截断或残差通道。

每个有效行在私有投影输出首列置 +inf。Muse 样本本地出现 3 个 +inf，双卡汇聚得 6 个，final_logit_softcapping=20 后读到 +20。V4.1 改末层共享专家输出。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | language_model.lm_head | logits_processor._gather_logits |
| Muse W8 | lm_head | compute_logits |
| Muse BF | lm_head | compute_logits |
| V4.1 | mlp.shared_experts.down_proj | torch._foreach_add |
| Llama BF | lm_head | logits_processor._gather_logits |
| Llama W8 | lm_head | logits_processor._gather_logits |

### 实现位置和允许的切换

[`service_nonfinite_ops.py:15`](../fault_injection/b3/service_nonfinite_ops.py#L15)  substitute   /   [`service_nonfinite_ops.py:30`](../fault_injection/b3/service_nonfinite_ops.py#L30)  confirm   /   [`bindings/outputs.py:85`](../fault_injection/b3/bindings/outputs.py#L85)  Outputs.compute

可选词表汇聚、softcap 前或共享专家 down_proj 的真实输出读边。必须保留实际截幅。

验收　核对三段计数或真实相加实参。其他列和权重保持，归还输出并撤钩。只能证明非有限值传播，无法定位核内溢出。

<a id="row-24"></a>

## #24  随机采样中的计数或噪声偏差

> 批次 5a    /    算子边界等价近似    /    采样随机性错误

`sampling.repeat_counter` 或 `sampling.exponential_noise`     Role  `sampler`

随机采样重复使用分位点，或某些词元的指数噪声分母偏大。

MRv2 对私有随机位置计数器按 1 取模，复用同一种子下的分位点。MRv1 在 probs / noise 之前将奇数词表列的指数噪声乘 65,536。按真实算法选择一个公开名。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | sampler | categorical_sample |
| Muse W8 | sampler | categorical_sample |
| Muse BF | sampler | categorical_sample |
| V4.1 | sampler | probs.div_.argmax |
| Llama BF | sampler | categorical_sample |
| Llama W8 | sampler | categorical_sample |

### 实现位置和允许的切换

[`service_sampling_ops.py:33`](../fault_injection/b3/service_sampling_ops.py#L33)  repeat_counter   /   [`service_sampling_cdf.py:28`](../fault_injection/b3/service_sampling_cdf.py#L28)  CategoricalRead.call   /   [`service_sampling_noise.py:26`](../fault_injection/b3/service_sampling_noise.py#L26)  DivisionRead.prepare   /   [`service_sampling_ops.py:16`](../fault_injection/b3/service_sampling_ops.py#L16)  scale_exponentials

按实际 categorical_sample 或指数噪声除法二选一。正温随机实测，禁止用贪心代验。

验收　温度须大于 0。以贪心请求为反例，保留掩码和原生全局 RNG。归还私有参数并卸钩。两个名字只占一个槽位。

<a id="row-26"></a>

## #26  注意力输出错入残差通道

> 批次 5b    /    输出效果代理    /    写入目的错误

`attention.destination_misdirect`     Role  `residual_destination`

写入目的错位会让未经门控或逆旋转的特征过早进入残差分支。

取同位置的 QSA 门控前值、MLA 逆旋转前值或标准注意力输出，按头顺序覆盖私有残差第 1 通道可容纳的前缀。由原生合并算子读取。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn | mlp_hyper_connection.combine_and_mix |
| Muse W8 | post_attention_layernorm | residual.add |
| Muse BF | post_attention_layernorm | residual.add |
| V4.1 | self_attn | npu_hc_post.residual |
| Llama BF | post_attention_layernorm | post_attention_layernorm.add |
| Llama W8 | post_attention_layernorm | post_attention_layernorm.add |

### 实现位置和允许的切换

[`service_destination.py:95`](../fault_injection/b3/service_destination.py#L95)  Q4Destination.attention   /   [`service_destination.py:118`](../fault_injection/b3/service_destination.py#L118)  V41Destination.attention   /   [`bindings/decoder.py:188`](../fault_injection/b3/bindings/decoder.py#L188)  Decoder.read_add   /   [`bindings/rms.py:146`](../fault_injection/b3/bindings/rms.py#L146)  CarriedResidual.add_destination

超连接、hc_post、标准残差或融合归一化。切到 pcp_manager 后只剩第 8 行恢复契约。

验收　保留原地址和无关通道，合并后释放私有实参。该代理仅验证错位传播，不证明发生越界写。

<a id="row-28"></a>

## #28  注意力归一化分母重复计入

> 批次 5b    /    输出效果代理    /    归约与分区错误

`attention.denominator_proxy`     Role  `attention_key_mass`

分块 Softmax 重放一组键的分母质量，使输出缩小。

在首个可分组的有效因果行按每 4 键一组，统一指数最大值，sink 仅计一次。令总质量为 D、首组为 G，交给门控或逆旋转的私有结果为 y′ = y × D / (D + G)。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn | qsa.gate.o_proj |
| Muse W8 | self_attn | sigmoid_gate.o_proj |
| Muse BF | self_attn | sigmoid_gate.o_proj |
| V4.1 | self_attn | mla.inverse_rotary.project |
| Llama BF | self_attn | o_proj.forward |
| Llama W8 | self_attn | o_proj.forward |

### 实现位置和允许的切换

[`service_replay.py:192`](../fault_injection/b3/service_replay.py#L192)  Q4Replay.gbsa   /   [`service_replay.py:255`](../fault_injection/b3/service_replay.py#L255)  V41Replay.mla   /   [`bindings/paged.py:105`](../fault_injection/b3/bindings/paged.py#L105)  proxy   /   [`bindings/paged.py:400`](../fault_injection/b3/bindings/paged.py#L400)  Paged.gated_read

可选 QSA 门控、MLA 逆旋转、Muse 后门控或 Llama 直连。只替换送往下游的私有结果。

验收　Muse 输入 2,181 token 的样本末次可见键为滑窗 2,049、全局 2,183。核实门控与输出投影，释放副本。未修改 Softmax 核。

<a id="row-30"></a>

## #30  归一化二阶矩高估与低估

> 批次 2    /    算子边界等价近似    /    归一化计算错误

① `norm.variance_over`     Role  `norm`

② `norm.variance_under`     Role  `norm`

二阶矩偏差改变归一化分母，接近零时 epsilon 的影响尤其明显。

令 m = mean(x²)，由真实输入、权重和原始 ε 计算 y′ = x × rsqrt(a × m + ε) × w。① a = 64。② a = 1/64。无权重时 w = 1。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.q_norm | rotary_emb.forward |
| Muse W8 | self_attn.qk_norm | attn.forward |
| Muse BF | self_attn.qk_norm | attn.forward |
| V4.1 | input_layernorm | dsa_v41_forward |
| Llama BF | input_layernorm | qkv_proj.forward |
| Llama W8 | input_layernorm | qkv_proj.forward |

### 实现位置和允许的切换

① [`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/rms.py:49`](../fault_injection/b3/bindings/rms.py#L49)  normalized   /   [`bindings/decoder.py:132`](../fault_injection/b3/bindings/decoder.py#L132)  Decoder.norm

与第 18 行共用核验部位。① 放大二阶矩，② 缩小二阶矩，二者都保留真实 epsilon。

② [`service_position_ops.py:63`](../fault_injection/b3/service_position_ops.py#L63)  normalized_operand   /   [`bindings/rms.py:49`](../fault_injection/b3/bindings/rms.py#L49)  normalized

切换增益方向要换公开名。不得通过修改第 18 行常数冒充二阶矩误差。

验收　两种变体分别核对输出与首读，保持 ε、权重、K 支路和非目标行。释放重算输出并卸钩。不能用 #18 的固定倍率代验。

<a id="row-31"></a>

## #31  前驱尺度误归属与固定倍率对照

> 批次 1    /    算子边界等价近似    /    尺度损坏与传递错误

① `quant.previous_token_scale`     Role  `projection`

② `quant.scale_transfer_corruption`     Role  `projection`

相同整数码可因读取错误尺度而产生不同幅值。四个证据对象必须分开判定。

① 31-B 保持 qₜ，实际 QMM 读取同请求上一有效位置的 sₜ₋₁。MRv1 索引投影仅取本步连续行。② F36 保持 qₜ 与源尺度，仅向目标读者传 sₜ / 256。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

① [`service_scale_history.py:23`](../fault_injection/b3/service_scale_history.py#L23)  predecessor   /   [`service_scale_history.py:163`](../fault_injection/b3/service_scale_history.py#L163)  History.commit   /   [`bindings/qsa.py:114`](../fault_injection/b3/bindings/qsa.py#L114)  PreviousScale.prepare

① 同请求已确认的前驱行尺度，换槽必须核身份。② 固定传输损坏独立启用。

② [`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

A 类提前反量化与 C 类核内同步无可替换在线点。F36 只作固定倍率对照。

验收　请求结束或清理即丢弃 History，禁止串请求。31-A 提前反量化尚无独立公开实现。31-C 是融合核写回与归约同步问题，见独立规范。两者均不能靠 F36 代验。

<a id="row-32"></a>

## #32  视觉图块输入低精度往返

> 批次 5c    /    算子边界等价近似    /    操作数精度损失

`vision.input_quant`     Role  `image_patches`

首层投影前的图像补丁经历一次低精度转换。

将私有图块输入转换为 FP8 E4M3FN，再回到原计算类型。让原生卷积或无偏置线性投影读取。Muse 两种精度均用 224×224 PNG 产生 256 个补丁。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | visual.patch_embed.proj | visual.position_add |
| Muse W8 | vision_encoder.conv1_linear | ln_pre |
| Muse BF | vision_encoder.conv1_linear | ln_pre |
| V4.1 | vision.patch_embed.proj | vision.blocks.0.norm1 |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_visual_ops.py:28`](../fault_injection/b3/service_visual_ops.py#L28)  e4m3fn_inputs   /   [`service_visual.py:92`](../fault_injection/b3/service_visual.py#L92)  Visual.project   /   [`bindings/outputs.py:164`](../fault_injection/b3/bindings/outputs.py#L164)  Outputs.patch

Conv3d 或线性图块输入。保留原权重、图块次序与首个下游读者。

验收　核实图像序号、位置加法或 ln_pre。归还原输入，排空并重置编码器和前缀。V4.1 语言缩模没有视觉塔。

<a id="row-37"></a>

## #37  量化舍入方向偏差

> 批次 1    /    算子边界等价近似    /    数值编码与重量化

`quant.rounding_bias`     Role  `projection`

向下取整会使量化误差持续偏向负值。

只选能复算出原最近舍入码的元素，保持 s 不变，改用 q′ = sat8(floor(x / s))。例如 −1.2 向下取整得到 −2，向零截断得到 −1。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.qkv_proj | npu_quant_matmul |
| Muse W8 | 5 族动态投影 | npu_quant_matmul |
| Muse BF | 不适用 | — |
| V4.1 | self_attn.indexer.wq_b | npu_quant_matmul |
| Llama BF | 未列入该夹具 | — |
| Llama W8 | 4 族线性投影 | npu_quant_matmul |

### 实现位置和允许的切换

[`service_projection.py:50`](../fault_injection/b3/service_projection.py#L50)  transform_projection   /   [`quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75)  invoke_qmm

仅动态 INT8 投影。负数反例区分向下取整和截向零，不改原始浮点输入。

验收　核验可复算掩码、未选中元素与源尺度，真实 QMM 读后释放临时码并撤钩。

<a id="row-38"></a>

## #38  跨卡求和前的本地量化误差

> 批次 5c    /    算子边界等价近似    /    通信数据错误

`comm.allreduce_quant.entry`     Role  `tp_local_quant_sum`

各秩的行并行部分和在汇聚前经过低精度压缩，误差会进入跨卡总和。

仅对业务 TP SUM 的 BF16 局部量取 s = max(abs(x)) / 127，最近偶数舍入为 INT8，再反量化为 BF16，交给原生 all_reduce。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn.o_proj | mlp_hyper_connection.combine_and_mix.prev_block_output |
| Muse W8 | self_attn.o_proj | tp_group.all_reduce |
| Muse BF | self_attn.o_proj | tp_group.all_reduce |
| V4.1 | self_attn.wo_b | hc_post.x |
| Llama BF | self_attn.o_proj | tp_group.all_reduce |
| Llama W8 | self_attn.o_proj | tp_group.all_reduce |

### 实现位置和允许的切换

[`service_tp_operand.py:58`](../fault_injection/b3/service_tp_operand.py#L58)  prepare   /   [`service_tp_operand.py:133`](../fault_injection/b3/service_tp_operand.py#L133)  decide   /   [`service_tp_sum.py:156`](../fault_injection/b3/service_tp_sum.py#L156)  TPSum.collective   /   [`bindings/decoder.py:222`](../fault_injection/b3/bindings/decoder.py#L222)  Decoder.reduce

行并行 o_proj 或 wo_b。仅真实 TP SUM，排除辅助 MAX、无关 DP/EP 通信与 TP1。

验收　逐秩记录尺度和汇聚后读者，排除尺度 MAX 及无关通信。归还私有发送实参。通信库保持原状。

<a id="row-39"></a>

## #39  矩阵乘累加范围异常

> 批次 5a    /    输出效果代理    /    中间精度与溢出

`matmul.accumulation_range`     Role  `matmul_inputs`

单项有限且精确和为零的内积，在有限精度累加时仍可能产生非有限值。

全部行有效时为原生 BF16 GEMM 构造全 K 抵消实参，前半段部分积为正、后半段为负。保留真实 GEMM 返回值。Muse BF16 末层 o_proj 样本记录 6,656 个 +inf。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | language_model.lm_head | logits_processor._gather_logits |
| Muse W8 | 不适用 | — |
| Muse BF | self_attn.o_proj | linear |
| V4.1 | self_attn.wo_b | wo_b.all_reduce |
| Llama BF | self_attn.o_proj | linear |
| Llama W8 | 未列入该夹具 | — |

### 实现位置和允许的切换

[`service_matmul_call.py:61`](../fault_injection/b3/service_matmul_call.py#L61)  OperandCall.prepare   /   [`service_matmul_ops.py:73`](../fault_injection/b3/service_matmul_ops.py#L73)  cancellation_vectors   /   [`service_matmul_v41.py:130`](../fault_injection/b3/service_matmul_v41.py#L130)  V41Range.apply   /   [`bindings/projections.py:171`](../fault_injection/b3/bindings/projections.py#L171)  Projections.linear_apply

按模型切换 head_gemm、bf16_gemm 或 output_gemm。必须是可见 BF16 GEMM 并核临时内存。

验收　检查原始输入及持久权重，归还私有实参。该结果不能证明累加寄存器损坏。Muse W8A8 的 o_proj 为 QMM，词表超 512 MiB 运算预算。

<a id="row-40"></a>

## #40  同页缓存更新错槽

> 批次 3    /    算子边界等价近似    /    写入目的错误

`kv.misdirect.in_block`     Role  `main_cache`

新 K/V 覆盖前一个历史位置，本应写入的新槽残留旧内容。

同请求同一物理页具备两步可核实历史时，用前两步内容预置新槽，把本步新值放到前一槽。MLA 按联合行处理。跨页、跨请求或历史不足时跳过。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn | generic_block_sparse_attention |
| Muse W8 | self_attn | attn.impl.forward |
| Muse BF | self_attn | attn.impl.forward |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | self_attn | attn.impl.forward |
| Llama W8 | self_attn | attn.impl.forward |

### 实现位置和允许的切换

[`bindings/paged.py:89`](../fault_injection/b3/bindings/paged.py#L89)  addresses   /   [`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`service_qsa_pages.py:192`](../fault_injection/b3/service_qsa_pages.py#L192)  main_rows   /   [`service_swa_write.py:130`](../fault_injection/b3/service_swa_write.py#L130)  JointWrite.route_joint

只在同请求同页相邻槽成立时错写。跨页、回收、索引池冲突或无历史均不能替代。

验收　核验真实两槽地址、所有权和注意力读者，返回前恢复原字节，停注失效前缀缓存。历史 previous_seed 对照不另计。

<a id="row-41"></a>

## #41  缓存尾列清零

> 批次 4 后补验    /    原机理一致    /    存储内容损坏

`kv.tail_corruption`     Role  `main_cache`

尾块掩码或搬运对齐异常使已发布缓存末端丢失。

发布后、注意力核读取前，按受审核的头宽将标准 V 的逐头尾 32 列或 MLA 联合行的尾部置零。区分本地分片和复制槽。

### 各模型入口与首读者

| 适用清单 | 默认入口或约束 | 对应读边 |
| --- | --- | --- |
| Qwen4 | self_attn | generic_block_sparse_attention |
| Muse W8 | self_attn | attn.impl.forward |
| Muse BF | self_attn | attn.impl.forward |
| V4.1 | self_attn | npu_sparse_flash_mla |
| Llama BF | self_attn | attn.impl.forward |
| Llama W8 | self_attn | attn.impl.forward |

### 实现位置和允许的切换

[`bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119)  changes   /   [`bindings/paged.py:138`](../fault_injection/b3/bindings/paged.py#L138)  temporary   /   [`service_tail.py:90`](../fault_injection/b3/service_tail.py#L90)  TailLease.call   /   [`service_v41_cache.py:153`](../fault_injection/b3/service_v41_cache.py#L153)  V41Cache.execute

标准分页逐头 V 尾列、QSA 主池或联合槽尾部。原址还原并核未选列与读取范围。

验收　保留其他列，验证真实读取消费后立即逐位归还刚发布的字节，检查复制组与清理摘要。第 4 批后补验，主标签为存储内容损坏。

## 核内离线诊断

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-33"></a>

### #33  分页解码内部累加

5b     /     归约与分区错误     /     核内离线诊断

分页注意力核跨页块归约时产生累加差异。固定输入和页表，独立比较参考累加与分页内核输出。仅限核内离线诊断。无在线首读或恢复命令。

核查　分页核分块与片内归约。见 docs/PRECISION_41_TAXONOMY.md 第 33 行。

<a id="row-34"></a>

### #34  图融合内部精度差异

5a     /     中间精度与溢出     /     核内离线诊断

图编译器融合和重排改变了中间有限精度计算。保留图、编译参数和相同输入，对照融合前后结果。eager 路径不提供该核内读边，离线记录。

核查　融合图与非融合精度对照。见 docs/PRECISION_41_TAXONOMY.md 第 34 行。

<a id="row-35"></a>

### #35  形状改变分块与浮点累加顺序

5b     /     归约与分区错误     /     核内离线诊断

相同数值在不同批量或序列形状下触发不同 tiling 和并行粒度。固定有效值，对照形状、分块计划与核内归约顺序。离线保留对照数据，不能从最终输出直接认定根因。

核查　输入形状与分块顺序。见 docs/PRECISION_41_TAXONOMY.md 第 35 行。

W6 diagnostics.csv 同列 31-C 核内子例，不增主行。诊断结果不能映射成精准运行时命令。

## 配置与独立工具

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-1"></a>

### #1  RoPE 伸缩配置错误

范围     /     配置和制品错误     /     配置或部署范围外

启动时的 rope_scaling 与训练约定不符，位置角度随长度偏离。对照模型配置和长上下文基准。用正确配置重建实例后复测。#6、#22 只验证运行时索引。配置由加载器读取，四模型均无在线注入点。

核查　模型 config 与 RoPE 参数。见 docs/PRECISION_41_TAXONOMY.md 第 1 行。

<a id="row-4"></a>

### #4  离线校准集失配

范围     /     配置和制品错误     /     配置或部署范围外

校准样本偏离生产分布，权重制品携带不合适的量化尺度。固定模型和评估集，替换校准集后重新量化。恢复已批准的制品并核验摘要。制品生成环节负责。#2、#12、#21 不能代验校准质量。

核查　校准制品与量化描述。见 docs/PRECISION_41_TAXONOMY.md 第 4 行。

<a id="row-5"></a>

### #5  模型缺少所需 RoPE 形态

范围     /     配置和制品错误     /     配置或部署范围外

实现或静态配置缺少训练时使用的位置编码变体。对照框架支持列表、配置与长序列行为，修复模型实现或配置后重启。模型构造阶段处理，无在线首读者。

核查　模型旋转结构与层族。见 docs/PRECISION_41_TAXONOMY.md 第 5 行。

<a id="row-25"></a>

### #25  独立 HCCL 通信故障

范围     /     通信数据错误     /     配置或部署范围外

链路丢包、超时等问题由独立通信工具处理。用通信测试的链路证据定位，按该工具的流程恢复。#38 只改变求和前的数值，无法覆盖链路问题。

核查　独立通信诊断，不能用 #38 代验。见 docs/PRECISION_41_TAXONOMY.md 第 25 行。

## 同源条目与平台条件

> 本节各项在所有模型均无正式公开命令、Role、在线写者、首读函数或可切换注入点。以下列出正确的调查入口。

<a id="row-27"></a>

### #27  与 #15 同源的别名缺陷

范围     /     存储别名错误     /     配置或部署范围外

原始条目描述了同一种临时别名更新丢失。复用 #15 的读写和恢复证据，按实际结构判定适用性。四模型均不增加第二个操作。

核查　复用 #15 的 service_alias.py 与别名读者，按原命令验收。见 docs/PRECISION_41_TAXONOMY.md 第 27 行。

<a id="row-29"></a>

### #29  特定硬件条件下的缺陷

范围     /     配置和制品错误     /     配置或部署范围外

问题依赖特定设备或指令路径，例如 310P 条件。在匹配设备、驱动与精度的独立环境复核，恢复原设备配置。不能将 910B 上的软件改值认作硬件缺陷。

核查　硬件预检与实际分派。见 docs/PRECISION_41_TAXONOMY.md 第 29 行。

<a id="row-36"></a>

### #36  BIOS 部署配置

范围     /     配置和制品错误     /     配置或部署范围外

宿主机 BIOS、NUMA 或电源管理不在推理进程内。由运维核验配置基线和变更记录，按平台流程恢复。模型中没有相应生产者或首读者。

核查　平台固件与配置变更记录。见 docs/PRECISION_41_TAXONOMY.md 第 36 行。

## 第 39 行的三种矩阵读边

将以下片段放回目标清单的 layer_roles.roles.matmul_inputs 处，整体替换角色对象。顶层 readers.read_accumulated_product 须与 reader 完全相同。它们是三种不同几何下的实例，只有原生加载与消费者均匹配时可用。

### Qwen4 的词表头

```json
{"scope":"model","path":"language_model.lm_head",
 "adapters":["head_gemm"],"reader":"logits_processor._gather_logits"}
```

以模型根解析，不能再加 layers.N。沿 service_matmul_head.Q4Range.read 到汇聚位置，核实分片的真实 BF16 GEMM。可选行全部有效且临时预算满足时才发放受审操作数。

### Muse BF16 与标准 Llama BF16 的输出投影

```json
{"scope":"decoder","family":"decoder","path":"self_attn.o_proj",
 "adapters":["bf16_gemm"],"reader":"linear"}
```

按解码器层根核对输出投影的输入与权重。执行时走 bindings/projections.Projections.linear_apply。Dense W8 的该处走 QMM，应保留 MATMUL_OPERAND_BUDGET 等清单限制，不可直接复制 BF16 片段。

### V4.1 的行并行投影

```json
{"scope":"decoder","family":"decoder","path":"self_attn.wo_b",
 "adapters":["output_gemm"],"reader":"wo_b.all_reduce"}
```

核对 service_matmul_v41.V41Range.apply 与 post 的实际读边。第 39 行操纵矩阵输入，第 38 行操纵其后 SUM 的局部输入。路径名相同不能替代时序证明。

> 上述三种均保持原全 K 抵消契约。若新融合实现只暴露合并结果，应先关闭当前分支，不能在归约后填入无穷值交差。

## 分页 KV 的两个独立误判

87 A3 的 Muse BF16 完整 52 层在 TP4 上首轮通过 17/21。其余 #14、#28、#40、#41 经过同一条分页路径。先确认本次读者的长度，再决定哪些复制头应当一致。

### 地址按实际消费者反查

FIA 读取冻结的 seq_lens_list，PA 使用 seq_lens。对非滑窗层结合 using_paged_attention 的真实分派判定。seq_lens_cpu、seq_lens_gpu 等仅作镜像诊断。取当前流阻塞回读的槽与块表，禁止把任意镜像默认为长度真源。

例如块长 128，L=129，物理块表为 [7,19]。末词逻辑位置 128，实际槽为 19×128+0=2432。若误读 L=128 就会期待余数 127，引发 PAGED_SLOT。地址吻合后仍要校验可见区、页号范围、末页和块表唯一性。

### 复制一致性与本秩恢复

32Q/2KV、TP4 下每秩 8Q/1KV。按 TP 组内部顺序分 [0,1] 与 [2,3]，不同 KV 头之间不能比较。W12 在复制组内只对齐步身份、分片、布局与有限性。哈希不同才分块记录 max_abs、max_rel、max_ulp。浮点差异不参与拒绝判定。#40 任一秩缺少可区分的相邻槽时全组跳过。

14 跨 INT4 量化阈值时以各自原始 K 重算并核实写后离散映射。#28 只改私有输出，验证输入页不变。#40 核相邻两槽，#41 核每头尾列。本秩读后恢复与写前原件逐字节一致，不允许浮点容差。

### 两轮蓝区验证分别计数

内测 100 代含 0.32/0.35 双开与双关的 32 代分页正例、60 代其他正例和 8 代定向反例。92 个正例零失败，8 个反例按设计产生拒绝计数。全 100 代完成 clean。前缀缓存明确关闭可跳过重置，未知状态必须阻断。

W8 另有 16 代双开分页实测，832 对通过。124 的四层单对可复现 TP4 的一对复制头。87 双对、52 层的修复后结果应独立核验，不能把首轮结果改写成同包 21/21。

依据 muse87-bf16-async-20261228/DIAGNOSIS.md、cycles.csv 与 W8 pairs.csv。以上为历史数据。W12 在本秩核对源张量与物理槽位，并在全 TP 组核对步身份、分区、布局与有限性。仅凭复制值差异不能识别错头。

## 从固定卡数组合转到真实拓扑

W9 解除二卡组合白名单，允许任意 DP ≥ 1 × TP ≥ 1 与可选 EP。实际准入取决于整除、头复制、真实进程组、角色分支及许可。

### bindings/topology.py 的 geometry 与 pin

| 对象 | 验证式 | 例子与拒绝情形 |
| --- | --- | --- |
| DP 与 TP | 均为正整数。常规 PP、DCP、PCP 为 1。Q 头数须能被 TP 整除。 | DP2×TP4 需要 8 名成员。PCP2 另限 DP1×TP1、无 EP、独立清单。 |
| K/V 头 | KV 能被 TP 整除时分片。否则 TP 必须能被 KV 整除并按头复制。 | KV2/TP4 产生两对。KV3/TP4 拒绝 TP_HEAD_PARTITION。 |
| 投影与专家 | 检查前馈宽度整除。EP 打开时按 DP×TP 核专家总数，核对真实所有者。 | 不整除报 TP_PARTITION 或 EP_PARTITION。Dense 不强取 EP 组。 |
| 组与身份 | service_replicas.observed_groups 取物理成员，control_groups 可给独立 Dense 引擎编号。 | 逻辑标签仅作控制对账。张量通信必须用本地真实组，不拼接虚拟通信组。 |

### V4.1 双栈的分支核对

0.32 MRv1 与 0.35 MRv2 分别核对行抽取、索引投影与采样。W4A8、W8A8 分别核实际量化方法、权重存储、scale 编码和专家本地范围。W4 专家与 W8 投影可共存，标签不决定单个模块的数据类型。

在 86 的 DP2×TP2/EP4、87 的 DP2×TP4/EP8 上，逐项收集多引擎能力交集、分支、全员清理证据及各自消费。零本地请求的专家属主也可能贡献远端结果。DP、TP 和 EP 的几何合格只说明容许继续绑定。

> 现场 V4.1 场景 3 通过不等于场景 1 全操作通过。正式包 W8 的 topology.pin 对多 DP 路径还有限制。W9 逐项结果不与 W6 或 W8 相加。

## W9 读边核查　V4.1 的运行栈与权重

> W9 同时核验 0.32 MRv1 与 0.35 MRv2。两栈分别检查真实输入、索引投影、采样器和专家权重。

### 先找真实输入轴，再核对采样器

| 维度 | 0.32 MRv1 路径 | 0.35 MRv2 路径 |
| --- | --- | --- |
| 准备输入 | quant_squeeze_v1.SqueezeV1._bind 沿 _prepare_inputs 观察原生输入。 | 切到 prepare_inputs 与 prepare_v2，调用 SqueezeV2.prepare，补入 batch.positions。 |
| 索引与缓存 | service_v41_rows.QueryRows.spans 核索引的有效区间。 | service_v41_v2_rows.V2ReplayRows.observe 只给出行证据。真实读者要另查 service_v41_cache.JointReader。 |
| 采样 | service_sampling_site.candidate 配合 inspect_reader 核指数除法。 | 检查 categorical 或 kernel_override 的随机读者。两个公开名仍按同一 #24 槽位记。 |

带分片的 Runner 不自动获得所有投影资格。例如 SqueezeV1 对应的 MRv2 兼容桥显式排除 batch_sharder，命中 D032_SHARDED_ROWS 时应保留原因。通用现象在投机验证轴上的分片能力与此不同。

### 专家编码与线性投影分别验证

bindings/adapters.upgrade 为适用的既有联合缓存清单补充专家格式。service_expert_domain 与 service_expert_storage 仍区分 W4A8_DYNAMIC 的打包码和 W8A8_DYNAMIC 的整数域。检查 _get_mlp_weights 返回实物、专家属主与本地数量，不能从模型名推算每层格式。

### 单独授权的专家变体

service_catalogue.py 将 weight.bitflip.int8 独立列为第 21 行的现场候选。bindings/expert_codes.py 的 candidate 要求显式许可及 expert_codes 适配器。source 根据实际方案区分 W4 打包 INT32 与 W8 INT8。

Tiles.install 对首个选中路由层每个本地专家的 W13 首个 65,536 字节块执行逐字节 XOR 1。W4 仅改变低半字节。ExpertCodes.read 检查 apply_gmm1 或 apply_gmm1_act_quant 的真实消费，Tiles.restore 反查所有权并逐块还原。

W9 已核验 W4A8 W13 快照。这一变体独立于 weight.scale_corruption，不占 W10 的静态 36 项，不能用尺度操作许可代替。
    
<a id="a5"></a>

## 读懂 A5 特有的注入点

先看 [设备识别和融合守卫](../fault_injection/b3/bindings/a5_device.py)，再按[适配说明](A5_ADAPTATION.md)找数值表示、投影、缓存或通信。接入宿主时从 [service_paired_commands.py](../dcatpfi_tools/service_paired_commands.py) 的 `standard_names` 和 `export_sibling` 跟到 [service_entry.run](../dcatpfi_tools/service_entry.py)。单独验 `test_a5_operators` 与 `test_sibling_cfe`。

## 可点击的函数断点

可按入口与参数搜索。行号反映文档生成时的源码，合流后优先使用函数签名。新模型或新算子出现前，先确认已走到目标调用栈。

| 链路 | 源码 | 定义 |
| --- | --- | --- |
| 通用复读 | [`dcatpfi_tools/service_entry.py:17`](../dcatpfi_tools/service_entry.py#L17) | `run(registry=False)` |
| 通用复读 | [`dcatpfi_tools/effect_client.py:497`](../dcatpfi_tools/effect_client.py#L497) | `route(argv, registry=False)` |
| 通用复读 | [`dcatpfi_tools/effect_client.py:319`](../dcatpfi_tools/effect_client.py#L319) | `_run(target, action, name, level, path, *, scope=None, request=None)` |
| 通用复读 | [`dcatpfi_tools/effect_worker.py:109`](../dcatpfi_tools/effect_worker.py#L109) | `_State.perform(self, worker, action, key)` |
| 通用复读 | [`dcatpfi_tools/effects/runtime.py:140`](../dcatpfi_tools/effects/runtime.py#L140) | `RuntimeBridge.__init__(self, runner, *, finite, spec)` |
| 通用复读 | [`dcatpfi_tools/effects/runtime.py:36`](../dcatpfi_tools/effects/runtime.py#L36) | `Boundary.restore(self)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:392`](../dcatpfi_tools/effect_sampling.py#L392) | `Sampling.attach(self)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:305`](../dcatpfi_tools/effect_sampling.py#L305) | `Sampling._frame(self, base, *args, **kw)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:121`](../dcatpfi_tools/effect_sampling.py#L121) | `Sampling._shard(self, base, *args, **kw)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:142`](../dcatpfi_tools/effect_sampling.py#L142) | `Sampling._verification(self, base, *args, **kw)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:168`](../dcatpfi_tools/effect_sampling.py#L168) | `Sampling._target_call(self, base, *args, **kw)` |
| 通用复读 | [`dcatpfi_tools/effect_channels.py:475`](../dcatpfi_tools/effect_channels.py#L475) | `Channels.project(self, row, cursor, total, offset)` |
| 通用复读 | [`dcatpfi_tools/effect_distribution.py:345`](../dcatpfi_tools/effect_distribution.py#L345) | `Distribution._ranked(self, raw, live, row, scale, best, budget, follow, permit)` |
| 通用复读 | [`dcatpfi_tools/effect_target.py:254`](../dcatpfi_tools/effect_target.py#L254) | `reconcile(hook, batch, blocks, result)` |
| 通用复读 | [`dcatpfi_tools/effect_sampling.py:408`](../dcatpfi_tools/effect_sampling.py#L408) | `Sampling.detach(self)` |
| 动态量化 | [`fault_injection/b3/service_worker.py:502`](../fault_injection/b3/service_worker.py#L502) | `resolve_sites(runner, profile, names, identity, boots)` |
| 动态量化 | [`fault_injection/b3/bindings/linear.py:106`](../fault_injection/b3/bindings/linear.py#L106) | `projection_set(runner, doc, name, identity)` |
| 动态量化 | [`fault_injection/b3/bindings/execution.py:58`](../fault_injection/b3/bindings/execution.py#L58) | `LinearBinding.attach(self)` |
| 动态量化 | [`fault_injection/b3/bindings/execution.py:79`](../fault_injection/b3/bindings/execution.py#L79) | `LinearBinding.execute(self, base, scheduler_output, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/bindings/execution.py:94`](../fault_injection/b3/bindings/execution.py#L94) | `LinearBinding.prepare(self, base, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/quant_squeeze_v2.py:135`](../fault_injection/b3/quant_squeeze_v2.py#L135) | `SqueezeV2.prepare(self, base, scheduler_output, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/quant_squeeze_join.py:10`](../fault_injection/b3/quant_squeeze_join.py#L10) | `local_spans(rows, scheduled, local_rows)` |
| 动态量化 | [`fault_injection/b3/bindings/projections.py:171`](../fault_injection/b3/bindings/projections.py#L171) | `Projections.linear_apply(self, paths, base, layer, x, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/bindings/projections.py:233`](../fault_injection/b3/bindings/projections.py#L233) | `Projections.quantize(self, base, x, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/bindings/projections.py:246`](../fault_injection/b3/bindings/projections.py#L246) | `Projections.product(self, base, *args, **kwargs)` |
| 动态量化 | [`fault_injection/b3/quant_squeeze_join.py:75`](../fault_injection/b3/quant_squeeze_join.py#L75) | `invoke_qmm(base, args, kwargs, *, module, source, produced, spans, spec, stats, sample=False, persistent=None, scale_read=None)` |
| 动态量化 | [`fault_injection/b3/service_projection.py:50`](../fault_injection/b3/service_projection.py#L50) | `transform_projection(x, q, scale, spans, spec)` |
| 动态量化 | [`fault_injection/b3/quant_squeeze.py:68`](../fault_injection/b3/quant_squeeze.py#L68) | `shared_codes(x, spec)` |
| 动态量化 | [`fault_injection/b3/bindings/guards.py:52`](../fault_injection/b3/bindings/guards.py#L52) | `GuardedBinding.dispatch_checked(self, site, call, base, verify, args, kwargs)` |
| 动态量化 | [`fault_injection/b3/bindings/execution.py:113`](../fault_injection/b3/bindings/execution.py#L113) | `LinearBinding.detach(self)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:15`](../fault_injection/b3/bindings/paged.py#L15) | `validate_site(m, g, partition, branch=None, index=None)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:159`](../fault_injection/b3/bindings/paged.py#L159) | `Paged.page_hooks(self)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:184`](../fault_injection/b3/bindings/paged.py#L184) | `Paged.capture(self, path, base, query, key, value, *args, **kwargs)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:278`](../fault_injection/b3/bindings/paged.py#L278) | `Paged.published(self, path, a, base, query, key, value, kv_cache, attn_metadata, output)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:228`](../fault_injection/b3/bindings/paged.py#L228) | `Paged._plan(self, path, a, meta, diag, packet, tokens)` |
| 分页读边 | [`fault_injection/b3/bindings/paged_agreement.py:159`](../fault_injection/b3/bindings/paged_agreement.py#L159) | `snapshot(a, meta, diag, tokens=1)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:89`](../fault_injection/b3/bindings/paged.py#L89) | `addresses(table, length, size, blocks, slot, radius)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:119`](../fault_injection/b3/bindings/paged.py#L119) | `changes(mode, gain, k, v, b, i)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:138`](../fault_injection/b3/bindings/paged.py#L138) | `temporary(pairs)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:201`](../fault_injection/b3/bindings/paged.py#L201) | `Paged.fia_params(self, a, base, *args, **kwargs)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:216`](../fault_injection/b3/bindings/paged.py#L216) | `Paged.paged_call(self, a, base, query, attn_metadata, output)` |
| 分页读边 | [`fault_injection/b3/bindings/paged_agreement.py:48`](../fault_injection/b3/bindings/paged_agreement.py#L48) | `distance(x, y, dim=1, *, steps=16)` |
| 分页读边 | [`fault_injection/b3/bindings/paged_agreement.py:87`](../fault_injection/b3/bindings/paged_agreement.py#L87) | `compare(tp, pairs, payload, size, dim=1, original=None)` |
| 分页读边 | [`fault_injection/b3/bindings/paged_agreement.py:111`](../fault_injection/b3/bindings/paged_agreement.py#L111) | `decide(tp, stage, local, payload=b'', *, original=None)` |
| 分页读边 | [`fault_injection/b3/bindings/paged.py:400`](../fault_injection/b3/bindings/paged.py#L400) | `Paged.gated_read(self, path, base, x, *args, **kwargs)` |
| 持久权重 | [`dcatpfi_tools/service_control.py:431`](../dcatpfi_tools/service_control.py#L431) | `Controller.command(self, action, payload)` |
| 持久权重 | [`dcatpfi_tools/service_dedicated.py:916`](../dcatpfi_tools/service_dedicated.py#L916) | `PairedControl._transition(self, ctx, name, ev)` |
| 持久权重 | [`fault_injection/b3/service_snapshot_budget.py:30`](../fault_injection/b3/service_snapshot_budget.py#L30) | `inventory(regions, mode, limits)` |
| 持久权重 | [`fault_injection/b3/service_worker.py:209`](../fault_injection/b3/service_worker.py#L209) | `Binding.step(self, stage, stamp, name)` |
| 持久权重 | [`fault_injection/b3/service_composite.py:180`](../fault_injection/b3/service_composite.py#L180) | `CompositeSession.step(self, stage, stamp, name, *, operation=None)` |
| 持久权重 | [`fault_injection/b3/bindings/projections.py:67`](../fault_injection/b3/bindings/projections.py#L67) | `WriteSet.install(self)` |
| 持久权重 | [`fault_injection/b3/service_projection.py:115`](../fault_injection/b3/service_projection.py#L115) | `PersistentOperands.operands(self)` |
| 持久权重 | [`fault_injection/b3/service_projection.py:124`](../fault_injection/b3/service_projection.py#L124) | `PersistentOperands.prepare(self)` |
| 持久权重 | [`fault_injection/b3/service_projection.py:179`](../fault_injection/b3/service_projection.py#L179) | `PersistentOperands.install(self)` |
| 持久权重 | [`fault_injection/b3/service_projection.py:230`](../fault_injection/b3/service_projection.py#L230) | `PersistentOperands.verify(self)` |
| 持久权重 | [`fault_injection/b3/bindings/projections.py:78`](../fault_injection/b3/bindings/projections.py#L78) | `WriteSet.restore(self)` |
| 持久权重 | [`fault_injection/b3/service_projection.py:234`](../fault_injection/b3/service_projection.py#L234) | `PersistentOperands.restore(self)` |
| 持久权重 | [`fault_injection/b3/bindings/restart.py:114`](../fault_injection/b3/bindings/restart.py#L114) | `RestartOperands.restore(self)` |
| 持久权重 | [`dcatpfi_tools/service_dedicated.py:91`](../dcatpfi_tools/service_dedicated.py#L91) | `reset_caches(call, ev, *, prefix, single)` |
| 持久权重 | [`dcatpfi_tools/service_dedicated.py:170`](../dcatpfi_tools/service_dedicated.py#L170) | `check_recovery_group(rows, groups, boots, stage, evidence)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/topology.py:16`](../fault_injection/b3/bindings/topology.py#L16) | `geometry(plan, tp, ep_width)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/topology.py:29`](../fault_injection/b3/bindings/topology.py#L29) | `pin(pc)` |
| 拓扑与 V4.1 | [`dcatpfi_tools/service_replicas.py:44`](../dcatpfi_tools/service_replicas.py#L44) | `observed_groups(worker_rank, pc, world, tp, dp, ep)` |
| 拓扑与 V4.1 | [`dcatpfi_tools/service_replicas.py:81`](../dcatpfi_tools/service_replicas.py#L81) | `control_groups(config, groups, count)` |
| 拓扑与 V4.1 | [`dcatpfi_tools/service_replicas.py:166`](../dcatpfi_tools/service_replicas.py#L166) | `verify_identity(front, by_engine, package)` |
| 拓扑与 V4.1 | [`dcatpfi_tools/service_replicas.py:292`](../dcatpfi_tools/service_replicas.py#L292) | `ReplicaDiscovery.start(self)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/joint.py:7`](../fault_injection/b3/bindings/joint.py#L7) | `axes(doc)` |
| 拓扑与 V4.1 | [`fault_injection/b3/service_v41_rows.py:101`](../fault_injection/b3/service_v41_rows.py#L101) | `QueryRows.spans(self, frame, layer, actual)` |
| 拓扑与 V4.1 | [`fault_injection/b3/service_v41_v2_rows.py:248`](../fault_injection/b3/service_v41_v2_rows.py#L248) | `V2ReplayRows.observe(self, batch, *, dp_index, original_execution, context)` |
| 拓扑与 V4.1 | [`fault_injection/b3/quant_squeeze_v1.py:72`](../fault_injection/b3/quant_squeeze_v1.py#L72) | `SqueezeV1.prepare_v2(self, base, scheduler_output, *args, **kwargs)` |
| 拓扑与 V4.1 | [`fault_injection/b3/service_v41_production.py:185`](../fault_injection/b3/service_v41_production.py#L185) | `V41Production.qmm(self, base, *args, **kwargs)` |
| 拓扑与 V4.1 | [`fault_injection/b3/service_sampling_site.py:102`](../fault_injection/b3/service_sampling_site.py#L102) | `inspect_reader(runner, model, *, measure=False)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/adapters.py:89`](../fault_injection/b3/bindings/adapters.py#L89) | `sampling_key(branch)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/interfaces.py:249`](../fault_injection/b3/bindings/interfaces.py#L249) | `review(fn, contract)` |
| 拓扑与 V4.1 | [`fault_injection/b3/bindings/operators.py:6`](../fault_injection/b3/bindings/operators.py#L6) | `resolve_operator(op, qualified, *, reviewed=())` |
| 宿主与设备 | [`dcatpfi_tools/service_paired_commands.py:45`](../dcatpfi_tools/service_paired_commands.py#L45) | `alias(name)` |
| 宿主与设备 | [`dcatpfi_tools/service_paired_commands.py:57`](../dcatpfi_tools/service_paired_commands.py#L57) | `standard_names()` |
| 宿主与设备 | [`dcatpfi_tools/service_paired_commands.py:89`](../dcatpfi_tools/service_paired_commands.py#L89) | `export_sibling(directory)` |
| 宿主与设备 | [`dcatpfi_tools/records.py:16`](../dcatpfi_tools/records.py#L16) | `unsection(name)` |
| 宿主与设备 | [`dcatpfi_tools/records.py:24`](../dcatpfi_tools/records.py#L24) | `selector(name)` |
| 宿主与设备 | [`dcatpfi_tools/service_entry.py:17`](../dcatpfi_tools/service_entry.py#L17) | `run(registry=False)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_device.py:69`](../fault_injection/b3/bindings/a5_device.py#L69) | `active()` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_device.py:74`](../fault_injection/b3/bindings/a5_device.py#L74) | `review(module, names=None)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_device.py:105`](../fault_injection/b3/bindings/a5_device.py#L105) | `require_edges(*names)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_device.py:110`](../fault_injection/b3/bindings/a5_device.py#L110) | `exposed(obj)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_float.py:19`](../fault_injection/b3/bindings/a5_float.py#L19) | `decode(q, fp4=False)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_float.py:31`](../fault_injection/b3/bindings/a5_float.py#L31) | `encode(x, fp4=False, floor=False)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_float.py:56`](../fault_injection/b3/bindings/a5_float.py#L56) | `scales(s)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_float.py:68`](../fault_injection/b3/bindings/a5_float.py#L68) | `store_scale(v, s)` |
| 宿主与设备 | [`fault_injection/b3/bindings/a5_float.py:89`](../fault_injection/b3/bindings/a5_float.py#L89) | `activation(q, s, x, spans, spec, *, fp4=False, block=None, previous=None)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:21`](../fault_injection/b3/bindings/a5_projection.py#L21) | `scheme(layer)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:38`](../fault_injection/b3/bindings/a5_projection.py#L38) | `producer(kind)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:44`](../fault_injection/b3/bindings/a5_projection.py#L44) | `validate(layer, k, n, expected)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:77`](../fault_injection/b3/bindings/a5_projection.py#L77) | `fields(layer, mode)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:102`](../fault_injection/b3/bindings/a5_projection.py#L102) | `derived(source, other, mode)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:122`](../fault_injection/b3/bindings/a5_projection.py#L122) | `FloatLease.prepare(self)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:130`](../fault_injection/b3/bindings/a5_projection.py#L130) | `FloatLease.install(self)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_projection.py:155`](../fault_injection/b3/bindings/a5_projection.py#L155) | `consume(owner, path, layer, x, spans, base, args, kw, lease)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:28`](../fault_injection/b3/bindings/a5_cache.py#L28) | `plane(cache, kind='win')` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:56`](../fault_injection/b3/bindings/a5_cache.py#L56) | `visible(swa, window, proof, kw)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:87`](../fault_injection/b3/bindings/a5_cache.py#L87) | `replace(view, private, report)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:107`](../fault_injection/b3/bindings/a5_cache.py#L107) | `mutation(mode, gain, rows)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:135`](../fault_injection/b3/bindings/a5_cache.py#L135) | `PackedRead.publish(self, base, cache, values, slots, **kw)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:151`](../fault_injection/b3/bindings/a5_cache.py#L151) | `PackedRead.prepare(self, state, q, kw)` |
| A5 投影与缓存 | [`fault_injection/b3/bindings/a5_cache.py:191`](../fault_injection/b3/bindings/a5_cache.py#L191) | `PackedRead.consume(self, base, q, **kw)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:12`](../fault_injection/b3/bindings/a5_paged.py#L12) | `selected(impl)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:47`](../fault_injection/b3/bindings/a5_paged.py#L47) | `Pages.row(self, b, i)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:52`](../fault_injection/b3/bindings/a5_paged.py#L52) | `Pages.values(self, b, i)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:57`](../fault_injection/b3/bindings/a5_paged.py#L57) | `Pages.gather(self, ids, length)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:69`](../fault_injection/b3/bindings/a5_paged.py#L69) | `Pages.edits(self, b, i, spec)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:87`](../fault_injection/b3/bindings/a5_paged.py#L87) | `install(owner, path, a)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:94`](../fault_injection/b3/bindings/a5_paged.py#L94) | `publish(owner, path, base, quant_key, quant_value, key_scale, kv_cache, attn_metadata)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_paged.py:101`](../fault_injection/b3/bindings/a5_paged.py#L101) | `read(owner, path, a, base, quant_query, query_scale, kv_cache, attn_metadata, **kw)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:11`](../fault_injection/b3/bindings/a5_comm.py#L11) | `wire(kind, payload, hidden, world)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:34`](../fault_injection/b3/bindings/a5_comm.py#L34) | `route(group)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:71`](../fault_injection/b3/bindings/a5_comm.py#L71) | `Wire.capture(self, base, x, *a, **kw)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:82`](../fault_injection/b3/bindings/a5_comm.py#L82) | `Wire.private(self, x)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:93`](../fault_injection/b3/bindings/a5_comm.py#L93) | `Wire.exchange(self, base, receive, send, *a, **kw)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:98`](../fault_injection/b3/bindings/a5_comm.py#L98) | `Wire.sum(self, base, x, *a, **kw)` |
| A5 分页与通信 | [`fault_injection/b3/bindings/a5_comm.py:109`](../fault_injection/b3/bindings/a5_comm.py#L109) | `Wire.forward(self, base, x)` |
