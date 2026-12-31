# 开发者上手、源码走读与多注入点手册

DemonCATPFI    0.5.0.dev2026123105      2026 年 12 月 31 日

从一次真实请求开始。先确认命令选择了哪条操作、哪一组 Worker 持有开关，再在目标行上依次观察生产者、首个读者和停注后的状态。每次实验只改变一个条件。

### 按任务选择入口

| 要做的事 | 从哪里进入 | 交付前要拿到什么 |
| --- | --- | --- |
| 接入已有模型 | 从正式清单选择 Role 和层，再用服务发现核对。 | 授权、实际模块集合、读取路径与恢复方法。 |
| 接入新结构 | 用 draft 解析元数据和权重头，按已有适配器描述分支。 | 复核过的模型摘要和最小闭环。 |
| 定位数值变化 | 从操作名查函数，绑定请求跨度，沿局部张量找第一处变化。 | 同一代的输入、消费、未选行和清理证据。 |
| 扩展一种运算 | 核对是否需要新契约、适配器或硬件能力声明。 | 正向、同值、多秩异常、失败回滚和实机结果。 |

### 两种运行场景

| 条件 | 场景 1　精准与通用 | 场景 3　轻量通用 |
| --- | --- | --- |
| 服务 | 原生 vllm serve，使用 --enforce-eager 和 Middleware | 原生 vllm serve，只挂统一 Worker 扩展 |
| 配置 | 精准配置选一份内置或自建清单，通过 permit 授权 | 现象配置提供服务别名、端口和作用范围，无需模型清单 |
| 控制 | 相同 UID 通过 0600 control.sock 控制全部引擎组 | VLLM_SERVER_DEV_MODE=1，回环 /collective_rpc |
| 执行 | 单前端或多前端共享主控。精准目标与外部共享 KV 隔离 | 支持 ACLGraph 及适用的 MTP、DFlash、DSpark 线性投机路径 |
| 切换 | 完成全组清理后，精准与通用可在本实例双向切换 | 仅使用通用操作。首组回包时须核对全部组停注日志。 |

随册速查表给出完整操作名、宿主名称和当前版本的函数起止行。本文中的行号定位到产品代码，文档编辑不改变函数位置。

## 准备一次可重复的本地调试

在主干源码根目录选择具备 CPU Torch 的 Python 环境。WHEEL 指向已校验的同版 wheel 绝对路径。下面从空的临时目录导入安装结果，测试夹具来自源码树。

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

| 用例 | 能确认的行为 | 还需在设备确认 |
| --- | --- | --- |
| test_effect_linear | 线性投机的行归属与确认接受的前缀。 | 真实采样器和模型的协议边界。 |
| test_paged_guard | 多秩屏障、地址约束和恢复异常。 | 真实页表、缓存格式及流同步。 |
| test_sibling_cfe | 宿主目录的相对路径、段名与实际命令。 | 宿主原生入口是否原样透传回执。 |
| test_a5_operators | 本地构造的低精码域、尺度和分支。 | A5 设备硬件、镜像和实际内核。 |

### 确认断点能落在同一个文件

查看 d.__file__ 与函数索引的相对路径。文件被镜像补丁替换时，在实际加载的方法上设置断点。记录完整模块路径、分支和 Worker 秩。暂停一个参与者会阻塞集体操作，多秩实机优先使用轻量回执。

> 成功导入与单元测试通过只是本地证据。实机还要检查同一请求的真实读者、停注结果和恢复请求。

## 从 CLI 追到全部 EngineCore

![图 D1　vLLM + vLLM-Ascend 四层软件实现栈与六类非侵入源码接入点](docs/diagrams/fig3_software_stack_and_access_layers.png)

> **【图 D1 说明与源码走读坐标】**
> 开发者在阅读产品源码或挂载断点时，应按图 D1 区分四层调用边界：顶层 `service_dedicated.py`（`Middleware` + `0600 control.sock`）与 `Runner.prepare_inputs` 负责多前端步边界排空与 `local_spans` 有效请求行提取；中间 Python 对象层与 `vllm_ascend` 补丁层分别承载方法级 `_bind`（接入 ①）、采样边界 `RuntimeBridge`（接入 ②）、底层算子实参替换与同核配对重算（接入 ③④），以及跨步物理缓存页槽短租约、TP AllReduce 发送缓冲包装与 `64 KiB` 零快照持久流式写入（接入 ⑤⑥）。左下橙色框标出了 `npu_grouped_matmul_swiglu_quant_v2` 与纯核内 `MegaMoE` 等 C++ 融合核物理可见边界（未暴露源张量统一返回 `FUSED_SOURCE_UNEXPOSED`）。

![图 D2　从 CLI 命令准入、全组 EngineCore 步边界排空到首读取证与双路径恢复的完整状态流](docs/diagrams/fig7_binding_drain_and_recovery_lifecycle.png)

> **【流程说明：一次 `enable → 业务请求 → status → disable` 在源码中的七步走读】**
> 1. **命令归一与准入（步骤 1）**：`service_entry.py:run` → `records.py:selector` 将规范名、宿主短名与 7 个历史兼容别名统一解析为规范操作名，`Controller.command` 检查适用性，工作进程核对启动凭证。启用冲突或不适用时返回 `RC=4, state_unchanged=true`。
> 2. **多前端步边界排空（步骤 2）**：`Controller.switch` 经 `0600 control.sock` 协调全部 `DP EngineCore` 执行 `drain_native`（默认上限 `90s`），确保无在途半步张量。
> 3. **全组原子安装与首读取证（步骤 3～4）**：全体 Worker 构建 `CompositeSession` 安装钩子或流式写入持久参数；真实业务请求穿过时仅改写 `local_spans` 有效行，首读者探针回填 `attempts / changed / hits`（同值记软跳过，返回 `HTTP 200`）。
> 4. **逆序卸钩与双路径恢复（步骤 5～7）**：停注再次排空并核验 `hooks=0, leases=0, bindings=0, owners=0`；临时与缓存项核验本秩 `0 ULP` 并重置 `prefix_cache / encoder_cache`，持久权重项（`#2/#12/#21`）开放调用 `reload_weights()` 流式复核写前 SHA256（失败则锁定全前端 `HTTP 503`）。



![图 D2　从 CLI 命令准入、全组 EngineCore 步边界排空到首读取证与双路径恢复的完整状态流](docs/diagrams/fig7_binding_drain_and_recovery_lifecycle.png)

> **【流程说明：一次 `enable → 业务请求 → status → disable` 在源码中的七步走读】**
> 1. **命令归一与准入（步骤 1）**：`service_entry.py:run` → `records.py:selector` 将规范名、宿主短名与 7 个历史兼容别名统一解析为规范操作名，`Controller.command` 检查适用性，工作进程核对启动凭证。启用冲突或不适用时返回 `RC=4, state_unchanged=true`。
> 2. **多前端步边界排空（步骤 2）**：`Controller.switch` 经 `0600 control.sock` 协调全部 `DP EngineCore` 执行 `drain_native`（默认上限 `90s`），确保无在途半步张量。
> 3. **全组原子安装与首读取证（步骤 3～4）**：全体 Worker 构建 `CompositeSession` 安装钩子或流式写入持久参数；真实业务请求穿过时仅改写 `local_spans` 有效行，首读者探针回填 `attempts / changed / hits`（同值记软跳过，返回 `HTTP 200`）。
> 4. **逆序卸钩与双路径恢复（步骤 5～7）**：停注再次排空并核验 `hooks=0, leases=0, bindings=0, owners=0`；临时与缓存项核验本秩 `0 ULP` 并重置 `prefix_cache / encoder_cache`，持久权重项（`#2/#12/#21`）开放调用 `reload_weights()` 流式复核写前 SHA256（失败则锁定全前端 `HTTP 503`）。


在场景 1 的正常请求与控制请求上分别观察一次。一个纯 Python wheel 通过唯一的 DemonCATWorkerExtension 向所有 Worker 提供注册入口。

### 命令与目标

dcatpfi_tools/service_entry.py:17 run

先看入口和动作。dcat 的 inject、query、clean 与 dcatpfi-registry 的 enable、status、disable 分别表达相同意图。保留每次返回码和标准输出。

dcatpfi_tools/records.py:35 selector

检查解析出的规范名。宿主短名和兼容输入在这一层归一。permit、发现记录及回执按规范名关联。

dcatpfi_tools/service_control.py:125 site_recipe

把选定操作与已声明的角色、层和读者关联。对比请求筛选前后的目标集合，确认没有扩张到未授权分片。

#### 启动租约与传输断点

- `bindings/config.py` 中的 `_load` 使用原始清单字节计算 `Config.digest`，`model_sha256` 可选且提供时严格核对。原生模式只要求控制中间件出现一次。
- `service_socket.control_slot` 串行化发布及监听。API 0 从发布前至退出持有本代排他租约。跟随前端只绑定有活动租约的目录。旧租约可独占且旧连接确认失活时，才移除经属主、类型和文件身份核对的失效入口。旧代证据保存在原目录。
- 在 `service_socket.call` 的 `sendall` 前后及 `b3_cli.execute` 的命名停注预查处设置断点。读取失败、请求未发完均返回 `RC=4` 和 `state_unchanged=true`。变更已发出后丢失回执返回 `RC=5` 与 `status_unknown=true`。两者均记录 `control_transport_error=true`。
- `tests/product_tools/installed_control_posix.py` 在独立 Linux 进程验证强杀后原地重启、活锁拒绝与私有目录。`test_control_edges.py` 核对 7 个兼容名和传输阶段。`test_padded_domains.py` 覆盖两组四秩的合成调度、首读和逐字节恢复。

#### 启动签发与控制器断点

1. 在 `bindings/config.py` 的 `publish()` 查看配置、当前启动的 `sampling` 记录与 `table`。`precision_commands()` 检查名称，`permit` 允许单项、子集或全部 46 个精准规范名。只有表内、已授权且各秩都有有效见证的目标写入 `targets`。可选专家操作需要在配置中显式声明。
2. 在 `service_entry.run` 区分 `names` 与 `visible`。前者解析显式调用，后者约束默认列表和按实例导出。`records.selector` 将宿主短名和 7 个兼容输入转成规范名。`sampling.noise_bias` 兼容旧脚本，开启时按指数噪声校验，查询与清理沿用活动绑定。
3. 在 `Controller.command` 核对操作名、所有者和绑定。`unbound_reason()` 读取与 `declarations.catalogue()` 相同的 `applicability()` 判据。缺少角色时，`inspect` 只给出未绑定描述与具体原因，不会构造不存在的首读者。
4. 对照 `b3_cli.execute` 与 `match_sampler`。按名查询和清理先核对同一份状态回执。若当前没有活动采样配方，回执中的 `applicable_sampler` 用于区分采样器错配与未激活。已激活时核对各秩的配方、所有者与代号，只将匹配的 `active_key` 作为 `expected` 传给清理操作。

`tests/product_tools/test_precision_commands.py` 覆盖正式清单、全量与子集授权、双入口、静态和实例导出。用 `q4_bf16` 的 `quant.saturation` 核对 `SERVICE_ITEM_INAPPLICABLE` 与 `INTEGER_PROJECTION_REQUIRED`，用 `v41` 的 `kernel_override` 核对 `SERVICE_SAMPLER_MISMATCH` 与 `applicable_command=sampling.repeat_counter`。两类启用拒绝都应返回 `RC=4`、`state_unchanged=true` 和可读取的 JSON 回执。

### 主控与步边界

dcatpfi_tools/service_control.py:582 Controller.switch

场景 1 的 1 至 N 个 API 前端共享 0600 control.sock。查看主控持有的操作代号、参与组和切换状态。空闲时精准与通用可双向切换。

dcatpfi_tools/service_dedicated.py:201 drain_native

确认每个 EngineCore 在步边界排空，默认上限 90 秒。缺组、超时或恢复不明时保留错误。持久重载另计等待时间。

> 只看某个 Worker 的局部安装成功容易漏掉其他副本。对照全部成员注册、实际消费和清理回执。

## 用同一实例验证多个注入点

![图 D3　共享动态量化“一写双读”链路（左）与融合算子核内不可见边界（右）](docs/diagrams/fig4_qsa_shared_dq_and_fused_boundary.png)

在 Qwen4 W4A8 融合投影中，按 TP 组大小 `n` 与全局 KV 头数 `k` 核对分片。较大的数须能被较小的数整除。每秩持有 `max(1, k // n)` 个 KV 头，每个 KV 头有 `max(1, n // k)` 份副本。`DP1 × TP4`、`k = 2` 时，TP 秩 0、1 读取头 0，秩 2、3 读取头 1。

> **【图 D3 说明：多消费者共享源与融合边界调试要点】**
> 在排查动态量化与 MoE 专家断点时需特别注意两类结构：一是左图 Qwen4 QSA 注意力的 `prepare_input_for_overlap()` 只执行一次 `npu_dynamic_quant`，其产出的 `(x_int8, pertoken_scale)` 同时喂给 `qkv_proj` 与 `gate` 两个 `npu_quant_matmul` 首读者，断点核验时必须确认两路消费者读取的是同一份改写结果；二是右图 `W13` 之后的 `npu_grouped_matmul_swiglu_quant_v2` 已将 `W2` 的输入量化封装在 C++ 核内，调试器不应修改上游融合开关去强行拆核。




多点指一个授权操作命中发现集合内的多层或多个模块。不同操作分代执行。筛选仅能缩小范围，不能创建模块或解除共同分片约束。

### 例一　Muse 全层共享归一化

前提是完整 52 层、声明共享 qk_norm、已授权 norm.output_gain。基线后执行启用，在活动查询前向同一服务发同题请求。

```bash
dcatpfi-registry enable norm.output_gain --layers 0-51 \
  --module-glob '*.self_attn.qk_norm'
# 发同题请求并保存响应
dcatpfi-registry status norm.output_gain
dcatpfi-registry disable norm.output_gain
dcatpfi-registry status norm.output_gain
```

按发现清单核对每秩的实际模块数、输入形状与 Q 分支首读者。TP4 每秩 8Q 对 1KV。模块在同层调用两次，K 分支应保持原值。撤销后再发同题请求。

### 例二　量化投影单点

在另一台已授权的 Muse W8A8 实例，只有发现结果为第 0 层 qkv_proj 且可执行持久恢复时，才使用以下目标。

```bash
dcat inject weight.requant_bias --layers 0 \
  --module-glob '*.self_attn.qkv_proj'
# 发基线同题请求
dcat query weight.requant_bias
dcat clean weight.requant_bias
```

> 动作失败也要确认清理。RESTART_REQUIRED 时维持全前端隔离，重启并以同题基线核对，禁止直接进入下一代。

## 让同一数学机理使用不同读者

下列片段描述清单的局部字段。编辑工作副本并保留其余声明。更换目标时还要同步顶层 readers 中对应的消费键，重新审核并在显式配置 `model_sha256` 时重算摘要。

### 带权 Q 归一化与共享 Q/K

```json
{"scope":"decoder","family":"attention","path":"self_attn.q_norm",
 "adapters":["weighted_q_norm"],"reader":"rotary_emb.forward"}
```

Qwen4 在注意力层检查 gamma、epsilon 和 Q 头布局。read_normalized_query 指向 rotary_emb.forward。线性状态层不属于此集合。

```json
{"scope":"decoder","family":"decoder","path":"self_attn.qk_norm",
 "adapters":["shared_qk_norm"],"reader":"attn.forward"}
```

Muse 按调用顺序分辨 Q 与 K，read_normalized_query 指向 attn.forward。核对后续 scale_query_by 与选中行。

### 从词表分片切到路由分片

```json
{"layer_roles":{"roles":{"head_reduction":{
  "scope":"decoder","family":"decoder","path":"mlp",
  "adapters":["router_reduction"],"reader":"router._compute_routing"
}}},"readers":{"gather_vocab_shards":"router._compute_routing"}}
```

在支持该分支的 Qwen4 清单中，第 19 行仍选择 lm_head.accumulation_precision。将同一 K 分块的部分积逆序合并，观察路由分数和派发。路由分数可改变而最终专家序号保持一致。

整份清单送检。未知适配器、读者矛盾或层集合为空时，应先核对源码与实际模块树。

## 用已有适配器接入新模型

新模型具有现成的运算语义和可观测首读者时，只需提供一份 dcat.model.1 清单。先取目标镜像的模型元数据，在已核验的解压目录执行下列命令。MODEL_DIR 指向可信的模型目录。

```bash
R=$(mktemp -d) || exit 1
SITE="$R/site"
python -m pip install --no-index --no-deps --target "$SITE" \
  ./demoncatpfi-0.5.0.dev2026123105-py3-none-any.whl
python -I -B tools/model_manifest --site "$SITE" draft "$MODEL_DIR" \
  --profile lab_dense --output "$R/lab.model.json" \
  --report "$R/draft.json"
```

### 逐项复核草稿

| 输入 | 复核要点 |
| --- | --- |
| 配置与权重头 | 确认架构、层根、量化族、打包方向和形状。可信模块树可用 --modules 提供。多候选时逐一核实。 |
| 视觉入口 | 仅根据 vision_config 与视觉补丁层推断。二维为 patch_linear，四维为 conv2d_patch，五维为 conv3d_patch。检查入口、网格与首读者。 |
| 角色声明 | 核对全部 18 个键，按实际子层选择已注册适配器。未提供的算子保留明确的不可用状态。 |
| 运行恢复 | 检查共享词表、KV 归属、通信分支及可重载能力。生成清单不授予写权限。 |

### 检查审批后的文件

```bash
python -I -B tools/model_manifest --site "$SITE" check \
  "$R/lab.model.json" --expected-sha256 "$APPROVED_SHA256" \
  --metadata "$MODEL_DIR" --report "$R/check.json"
```

APPROVED_SHA256 来自已复核清单。输出文件应尚不存在。先只读发现，再授权一个可观测操作，验证本次命中、消费与清理。缺少真实分支时由开发者补共享适配器。

## 从请求跨度到首读者

prepare_inputs 阶段记录请求顺序与本步实际调度量。线性层输入可能包含图对齐、跨秩填充或子批视图。目标是找到本地张量中每段有效行以及对应请求。

### 投影入口的两处断点

fault_injection/b3/bindings/execution.py:94 LinearBinding.prepare

在投影执行前读取本地分片、参数形状、有效跨度和当前代号。张量维度相符只能确认几何，还要核对逻辑所有者。

fault_injection/b3/quant_squeeze_join.py:10 local_spans

把请求的全局行段与本地视图范围相交，换算为局部行号。保留请求身份，剔除填充。检查同批操作是否确有两个独立请求。

### 手算一个合批样例

| 项目 | 全局半开区间 | 投影视图内的区间 |
| --- | --- | --- |
| 请求甲 | [0,3) | 视图覆盖 [2,8)，所以只取 [0,1)。 |
| 请求乙 | [3,7) | 取 [1,5)，即四个有效词元。 |
| 对齐 | [7,8) | 本地 [5,6) 不参与计算。 |

### 怎样区分第 9、10、15 行

对同一批激活分别比较端点码数、零码数和各行步长。饱和主要改变端点，数值挤压使小幅值合并。同批偏差要求共享尺度真实覆盖两个请求。检查 QMM 同时收到了本次码和尺度。

> 填充行的值、未选请求和原权重都应保留。合并后的回执需要能反查每一段的真实请求。

## 视觉补丁的三个操作数

使用当前请求携带的图片，关注首次 Prefill。先核实 grid 和补丁顺序，核对编码塔真实执行，再沿模块、函数和第一个读者定位。

### 从补丁视图到实际投影

fault_injection/b3/service_visual_ops.py:83 patch_operands

从当前调用取 x、W、b，构造本次私有操作数。计算精度作用于三者，输入窄化只作用于 x。对称伪量化按各自张量取尺度，支持 2、4、8 位，静态默认 4 位。

fault_injection/b3/service_visual_read.py:41 PatchCall.project

调用真实 F.linear、F.conv2d 或 F.conv3d，保留 stride、padding、dilation 和 groups。检查操作数流至计算边界，输出转回入口 dtype。

fault_injection/b3/service_visual_cache.py:157 release_local_encoder

装卸时配合 reset_encoder_cache 与 reset_prefix_cache 失效相关缓存。确认清理后的图像再次触发编码塔。

### 区分三个观测层级

| 边界 | 可复核内容 |
| --- | --- |
| 模块 | 原始输入和持久 weight、bias 保持原值，输出可能改变。 |
| 函数 | 对照实际投影实参。msProbe 可配合 L0、L1 和 mix，按采集层级读取。 |
| 首读者 | Qwen4 检查 visual.position_add 与后续 blocks.0.norm1。Muse 检查 ln_pre。 |

对空间填充，用实际卷积核、步幅与原填充确定左、上位移并保持输出网格。线性入口不具备此卷积几何。

## 核对可变状态与通信边界

同一层可能有多个视图指向同一块存储，也可能在各个秩上存着不同分片。从生产者开始记录物理归属、步长与可见区间。

### 从槽号查到当步消费者

| 数据 | 如何定位 | 如何做反例 |
| --- | --- | --- |
| 分页 KV | 用 slot_mapping 定位页与页内槽，用 block_table 和实际可见长度反查读者。 | 造一个只写未读的尾槽。没有本步真实消费时不能报有效命中。 |
| MLA | 在联合行定位压缩内容与旋转分量。按实际分块和 576 维步长计算物理偏移。 | 换一个不含目标分量的切片，确认未选列保持原字节。 |
| GDN | 同时检查 data_ptr、stride 和 storage_offset，沿持有者回查可见读者。 | 制造连续副本对照，区分失去别名与未发生写入。 |
| MoE | 关联源 token、TopK 槽、专家和反排列系数，确认真实 combine。 | 选非自逆排列，使正向与逆向映射产生可判别的差异。 |

### V4.1 的有效行与物理行

`_prepare_inputs` 或 `prepare_inputs` 提供本步真实请求跨度。记跨度长度之和为 `n`，外层张量行数为 `m`。每个 DP 副本独立核对 `0 < n ≤ m` 及 TP 组内的行归属。以本秩 3 个有效词元、8 个物理行为例，5 个填充行进入下列不同路径。

| 标准行 | 算子和首读者 | 填充与核验 |
|---|---|---|
| 26 | `hc_pre` → `_forward_attention` → `hc_post` | 注意力返回 3 行或 8 行均取前 3 行。私有残差仅改指定通道的完整头，尾部 5 行和未选列保持原始位模式。 |
| 38 | 本地 BF16 部分和 → TP SUM → `hc_post` | 对物理发送块使用同一 INT8 尺度。分别记录 `valid_changed` 和 `padding_changed`，只有前者大于零才计入命中。 |
| 39 | `wo_b` → `vllm::unquantized_gemm` → TP SUM → `hc_post` | 有效行执行全 K 抵消。私有左操作数的 5 行填充为精确零，右操作数为有限值。保留原生 GEMM 和规约的真实结果。 |

停注后核验所有挂钩已卸除。按本秩写前张量的字节检查恢复，另用同题请求观察输出。填充行不计入业务命中。

### 多秩验证如何分工

跨秩对齐结构、操作代号、阶段、参与者及离散索引的归属。各秩分别比较自己先前持有的数据。分片、规约次序和本地数值可以不同，恢复判据是本秩 0 ULP 且原始字节一致。

### 通信前还是通信后

对第 38 行，在原生规约之前量化本地加数。核查通信组、形状与 SUM 语义不变。端口超时或链路错误由独立通信任务定位，不据此判定局部量化误差。

## 持久权重恢复的两条出口

第 2、12、21 行会触及持久分配。使用专用服务并预先核对模型来源、写入许可、加载器、原始介质可用性和重启条件。

| 阶段 | 必须留存的记录 | 失败时怎样处理 |
| --- | --- | --- |
| 只读准备 | 有效参数、别名、作用秩、原始摘要、派生副本和选择边界。 | 授权、布局或成员未确认时不写。 |
| 排空与写入 | 按物理分配去重。64 KiB 流式原址写入，snapshot_bytes_held=0。 | 部分写入也进入恢复路径，不能只撤销包装。 |
| 业务验证 | 检查真实权重读取、词表共享、派生尺度或专家码，并对照目标外区域。 | 没有读者证据就记录未证实，仍须恢复。 |
| 停注 | 排空各 EngineCore，解除包装，在原生配置上下文调用 reload_weights()。 | 等待全组结果，重载时长独立于步边界排空。 |
| 复核 | 逐秩重算摘要，核验派生状态、缓存、回执和复测请求。 | 无法恢复时全前端 HTTP 503，保留 RESTART_REQUIRED 并重启。 |

### 零快照的含义

插件不保留原权重的整块副本。摘要可以核验还原结果，不能据此复原数据。实际重载仍要读取可信权重，框架可能使用额外的内存与 I/O。

> Muse 的词表重载与 DeepSeek 的停注隔离是不同验收分支。前者需要恢复摘要，后者需要每个前端都确认拒绝业务流量。

## 通用现象如何跟随真实采样行

以 effect.repeat 为例。选定客户端、定位采样行、识别正文、修改候选分数和记录最终词元分别可观测。

### 建议的三处断点

dcatpfi_tools/effect_client.py:502 route

核对目标别名、服务端口和场景。场景 1 使用认证控制套接字。场景 3 使用回环开发接口，先检查同一启动代的参与组。

dcatpfi_tools/effect_channels.py:475 Channels.project

scope=auto 根据 Recipient 或 PairedTag 辨别正文。按实际接受的词元推进状态。投机草稿中被拒绝的候选不得污染下一步。

dcatpfi_tools/effect_distribution.py:433 Distribution.apply

将行号投影到当前词表分片，核对复读目标、合法词元和分数变化。分别记录被修改的行、真实选择的 ID 与最终可见文本。

### 线性投机与 ACLGraph

对 MTP、DFlash 和 DSpark 检查实际运行时返回的接受长度、确认词元和请求映射。用两条交错请求加一条提前结束的请求，核对状态不会移到另一个序列。

### 负向样例

对无法确定正文的协议显式选 body，检查拒绝依据。对投机 NaN 保留只读预检。仅见首组时保留完整日志，通过同一代回执验证全部组停注。

## 新算子分支的实现与测试

先判断现有契约能否表达数值变化，再判断真实计算的生产者和读者是否已经存在。改动限于缺失的语义。

| 需求 | 优先落点 | 核验方式 |
| --- | --- | --- |
| 改变层或读者 | 模型清单中的 family、path、adapters 与 reader。 | 检查声明、权重头、模块树和实际首读。 |
| 复用算法接入同类核 | bindings 的分支适配器和输出调用。按签名与能力选择。 | 原生参数顺序、步长、输出类型和相邻分支保持一致。 |
| 定义数学机理 | 契约、公开名、参数范围、计算与消费判据。 | 给出可手算输入、参考结果、同值反例和失败恢复。 |
| 硬件低精路径 | 检查码域、分组、尺度布局与设备能力。 | 比较解包值、实际算子输入与重载后的派生值。 |
| 无法观测的融合核 | 明确记录未暴露的中间量或消费者。 | 不以输出扰动代替内部寄存器证据。 |

### 将最小用例扩展成服务用例

先用一层和一组有效行确认参照结果。再加入请求合批、跨页、异构分片、缺席成员和清理中断。最后对同一服务依次运行基线、活动、清理、恢复与跨线切换。

### 如何使用后面的断点表

按标准行从每个操作的计算函数进入，随后查《函数断点索引.csv》中的绑定与服务函数。文件路径按仓库根目录解析。层或设备未暴露相应输入时，保留发现结果与未执行原因。

## 精准操作断点　标准行 2 至 7

### 2　weight.requant_bias

fault_injection/b3/primitives.py:37 offset_signed_codes

角色 projection。条件为量化投影，持久许可。根据实际码域处理目标权重。按物理分配去重，将带偏差的量化码写回分片，保留偏移参数的对应关系。

先记录权重摘要，发起真实投影，再确认读取了同一分配。重载后检查所有副本的摘要。

### 3　activation.swiglu_precision

fault_injection/b3/service_gate_ops.py:24 reduce_gate

角色 shared_gate。条件为可读的门控激活。把门控投影拆成 Gate、Up，仅降低 Gate 的有效精度。真实 SwiGLU 计算 SiLU(Gate) 与 Up 的逐元素积。

比较门控变化与未选 Up 字节。此处复现训练差异在前向路径上的一种表现。

### 6　rope.position_clip

fault_injection/b3/service_position_ops.py:34 logical_rows

角色 rotary。条件为跨过位置上界。位置越过契约上界后按上界读相位表，多个位置共享旋转相位。用实际位置判断，避免把分词前字符数当成长度。

对照界内行与越界行。检查相位读者与旋转后的 Q、K，短输入可同值。

### 7　mlp.contribution_loss

fault_injection/b3/service_expert_ops.py:8 mlp_rows

角色 mlp_output。条件为可读的前馈残差。在有效行上抑制部分 MLP 输出，残差分支仍读取自己的输入。用于检查前馈参数配置错误的影响。

比较进入残差的两路值，核对受影响的行与最终消费者。

## 精准操作断点　标准行 7 至 10

### 7　moe.expert_overflow

fault_injection/b3/service_dispatch_ops.py:61 checked_dispatch

角色 expert_capacity。条件为专家合并系数可见。依据真实派发顺序选取超容量项，在反排列合并前修改路由系数。记录源 token、选择槽、专家和逆排列。

分别检查 AlltoAllV 与 MC2。非自逆样本能区分正排列和逆排列。融合核内无可见合并系数时记录局部不可见。

### 8　pcp.restore_padding

fault_injection/b3/bindings/pcp.py:12 padding_mask

角色 residual_destination。条件为PCP 有真实填充行。用 PCP 重排与实际填充掩码找出已经初始化的填充行，将选中的恢复索引指向该合法行。

比较恢复前后的源行号和首个消费张量。没有可用填充时应跳过。

### 9　quant.saturation

fault_injection/b3/primitives.py:171 activation_quant

角色 projection。条件为动态量化激活。缩小逐行步长 s，按 round(x/s) 编码并截到 INT8 范围。较大的幅值落在相同端点，失去彼此差异。

比较端点占比与实际 QMM 读入的码、尺度。常量零行不作为饱和证据。

### 10　quant.scale_overestimate

fault_injection/b3/quant_squeeze.py:79 _encode

角色 projection。条件为动态量化激活。按行高估动态尺度，用放大的步长重新编码。不同的小幅输入落入同一量化格。

核对零码占比、有效码数量及矩阵乘输入。与第 9 行的端点饱和分开统计。

## 精准操作断点　标准行 11 至 14

### 11　quant.activation_requant

fault_injection/b3/primitives.py:171 activation_quant

角色 projection。条件为目标量化投影。对选中投影的真实激活和逐行尺度执行粗粒度重量化。量化误差首先出现在送入矩阵乘的操作数。

按层对照输入、重编码值和读者结果。相同模型中其余层的量化方法保持原样。

### 12　lm_head.vocabulary_collapse

fault_injection/b3/service_vocabulary_ops.py:31 quantized_rows

角色 vocabulary。条件为词表头，持久许可。按本秩词表范围对目标行做低精度编码与写回。不同隐藏状态投到这些词行时，局部分数区分度下降。

核对分片范围与共享存储，确认词表头读到写入行。清理核对重载和本秩字节。

### 13　moe.router_round

fault_injection/b3/service_dispatch_ops.py:15 quantize_scores

角色 expert_routing。条件为可见的非哈希门控。在非哈希路由打分后降低有效精度。相近候选可能并列或换序，真实 TopK 和专家核继续消费。

记录分数、逻辑专家号、权重和首读分支。分数发生变化时，专家集合仍可能相同。

### 14　kv.key_quant.int4.token_post

fault_injection/b3/primitives.py:99 key_quant

角色 main_cache。条件为真实键槽发布后。按槽和 token 对位置旋转后的键分量进行四位量化往返。联合 KV 只处理布局声明中的目标分量。

核对槽号、页代、旋转维与注意力读取，检查非目标字节及读后还原。

## 精准操作断点　标准行 15 至 18

### 15　quant.batch_scale_crowding

fault_injection/b3/quant_squeeze.py:68 shared_codes

角色 projection。条件为同一步至少两个请求。至少两个请求同处一步。合并真实有效行求绝对最大值，用 amax/127 重编 INT8，较小请求损失分辨率。

记录请求数、跨度、共享尺度及 QMM 消费。单请求的多行和调度填充都不能充当第二个请求。

### 16　vision.compute_precision

fault_injection/b3/primitives.py:84 mantissa

角色 image_patches。条件为真实图像，编码塔执行。本次调用的输入、权重和可用偏置转成 FP16 并截去指定尾数位。真实投影计算后转回入口 dtype。

比较函数实参与模块持久参数。跟踪位置加法或 ln_pre，再观察视觉块和语言层的激活。

### 17　vision.spatial_padding

fault_injection/b3/vision.py:42 asymmetric_patch_padding

角色 image_patches。条件为四维或五维真实卷积。按卷积核、步幅、膨胀与原始填充计算左侧和上侧补零量，按需裁去右侧和下侧，保留输出网格与时间轴。

核对边缘响应、卷积形状和读者。Linear 没有可用的卷积空间几何。

### 18　norm.output_gain

fault_injection/b3/primitives.py:11 norm_output

角色 norm。条件为归一化返回值可见。放大真实归一化结果，用于观察幅度异常传播。该操作只表示输出效果。

比较送到下一层的分量，区分原始残差与归一化结果。

## 精准操作断点　标准行 18 至 20

### 18　norm.split_reduce

fault_injection/b3/service_position_ops.py:82 split_reduce

角色 norm。条件为可获得归一化操作数。对真实 RMS 输入做分块 BF16 归约，将逆平方根与乘法分开执行。固定分组也可产生数值差异。

同输入复算与整段归约的差，检查输出消费。固定计算顺序不保证每次结果随机变化。

### 19　lm_head.accumulation_precision

fault_injection/b3/service_reduction_ops.py:12 orders

角色 head_reduction。条件为可分组的局部词表或门控。沿 K 维分组计算本地部分积，以逆序合并 BF16 结果。有限精度加法对次序敏感。

保持输入和分组相同，检查汇聚前的局部分数与真实下游。

### 20　projection.input_buffer_swap

fault_injection/b3/service_projection.py:174 transform_projection

角色 projection。条件为存在合法的同形前驱。按可用的同形前驱替换选中投影的输入，观察来源错误向后传播。

检查前驱来源、本步输入与实际投影调用，单独记录首次无前驱的情况。

### 20　projection.input_fp16_cast

fault_injection/b3/service_projection.py:74 linear_compute

角色 projection。条件为可读浮点或量化投影。浮点投影使用 FP16 乘法。动态量化层先窄化激活，再调用真实动态量化和原生 QMM。

查实际子层的浮点或量化类型，比较函数取参和读者，排除仅替换输出的情况。

## 精准操作断点　标准行 20 至 22

### 20　vision.image_previous

fault_injection/b3/service_visual_ops.py:36 previous_patches

角色 image_patches。条件为有效补丁对。依据网格和实际补丁顺序，在合法跨度内用前驱补丁替换目标。保持形状与存储类型。

记录来源和目标对，比较位置加法前的投影。不能跨不相关请求借用图像。

### 20　vision.operand_quant

fault_injection/b3/service_visual_ops.py:48 symmetric_quant

角色 image_patches。条件为真实图像与可见投影。输入、权重和可用偏置各自按张量求对称尺度，舍入、裁剪再反量化。支持 2、4、8 位，静态默认 4 位。

核对三组独立尺度、真实卷积或线性调用及返回 dtype。持久权重和偏置逐字节不变。

### 21　weight.scale_corruption

fault_injection/b3/primitives.py:133 expand_peak

角色 projection。条件为权重尺度，持久许可。改变权重解码使用的 weight_scale。若有物化的 weight_scale_fp32，一并核对其分配、共享关系与读取。

核对整数权重码不变、尺度读者有变化。清理后重载并逐分配校验尺度及派生副本。

### 22　rope.offset_wraparound

fault_injection/b3/service_position_ops.py:22 offset_rows

角色 rotary。条件为行偏移跨回绕阈值。用真实行字节步长计算有符号 16 位乘法回绕，并将负偏移映射至表内合法位置。

比较逻辑偏移、回绕值、实际读行与相位。未跨阈值时可跳过。

## 精准操作断点　标准行 22 至 24

### 22　rope.position_row_swap

fault_injection/b3/service_position_ops.py:34 logical_rows

角色 rotary。条件为存在不同的合法相位行。在已分配相位表中替换选定位置的读取行，观察错行的输出效果。

核对表行与旋转输出。效果不能单独证明发生了地址算术溢出。

### 23　projection.fp16_overflow

fault_injection/b3/service_nonfinite_ops.py:28 natural_overflow

角色 projection_output。条件为有限峰值可构造对照。利用各行实际峰值与符号构造有限因子，在 FP16 执行 baddbmm，并保留 FP32 有限参考。

检查同号无穷或软截断后的边界值及下游消费，记录输入是否全有限。

### 23　projection.nonfinite

fault_injection/b3/service_nonfinite_ops.py:82 substitute

角色 projection_output。条件为可观测的投影列。在真实投影的指定列置入非有限值，观察后续算子对该值的处理。

按列检查读者与分类计数。此证据说明异常传播，不确定上溢的数值原因。

### 24　sampling.exponential_noise

fault_injection/b3/service_sampling_ops.py:16 scale_exponentials

角色 sampler。条件为指数除噪分支，随机请求。保留本次随机抽样，只放大有效行奇数列的指数噪声。概率除以改变后的噪声再取 argmax。

核对真实除数、候选分数与最终 ID。此处模拟指数误差对采样的影响。

## 精准操作断点　标准行 24 至 28

### 24　sampling.repeat_counter

fault_injection/b3/service_sampling_ops.py:33 repeat_counter

角色 sampler。条件为计数采样分支，随机请求。仅替换分类采样器使用的位置计数，使随机数索引重复。注意力和 KV 的位置不变。

比较私有计数、采样行和词元 ID。此为采样后果代理。

### 26　attention.destination_misdirect

fault_injection/b3/service_destination_ops.py:37 Captured.operand

角色 residual_destination。条件为残差目的实参可读。在本次合法的残差私有实参中改变写入对应关系。按实际维度与有效行决定可操作范围。

核对目标列、邻接未选列和合并读者。`ResidualRead.reader` 应看到与 `hc_pre` 同一份物理残差和相同的请求跨度。只复现覆盖效果，地址始终在合法分配内。

### 27　attention.alias_write_loss

fault_injection/b3/service_alias.py:13 equal_bits

角色 alias。条件为可见的可写状态别名。用私有副本承接本应回写原状态的更新。下一读者从同一代原存储读到缺少此次更新的值。

对照指针、偏移、步长和被读槽。复核 GDN 或联合缓存的具体状态布局。

### 28　attention.denominator_proxy

fault_injection/b3/service_replay_ops.py:10 replay_row

角色 attention_key_mass。条件为有效键组与实际输出。按可见键组重算归一化分母相关贡献，把受影响结果送入门控前的实际读者。

检查因果掩码、有效键数量和首读结果。该代理不证明硬件切分器的具体逻辑。

## 精准操作断点　标准行 30 至 31

### 30　norm.variance_over

fault_injection/b3/service_position_ops.py:113 normalized_operand

角色 norm。条件为可见的 RMS 输入。在归一化路径放大方差项，逆平方根缩小。保持通道对应和原始权重。

对齐 epsilon 与归约维，比较目标行幅度下降及后续读者。

### 30　norm.variance_under

fault_injection/b3/service_position_ops.py:113 normalized_operand

角色 norm。条件为可见的 RMS 输入。按契约缩小方差项，逆平方根增大。接近零时仍以实际 epsilon 限定结果。

比较输出幅度、有限性与真实消费，检查残差未改动。

### 31　quant.early_dequant

fault_injection/b3/service_projection.py:74 linear_compute

角色 projection。条件为INT8 权重投影与两侧尺度。取同一有效行的两侧 INT8 码及对应尺度，先解码到 BF16 再乘。舍入位置随之改变。

与整数乘后反量化比较，核对真实读者和有效行。该入口针对可见的 INT8 权重线性层。

### 31　quant.previous_token_scale

fault_injection/b3/service_scale_history.py:23 predecessor

角色 projection。条件为同请求相邻位置。沿请求内的相邻位置将前一词元的真实尺度交给当前行，整数码仍属于当前行。

核对同请求、连续位置与生产来源。没有可证明前驱的行跳过。

## 精准操作断点　标准行 31 至 34

### 31　quant.scale_transfer_corruption

fault_injection/b3/primitives.py:163 transfer_scale

角色 projection。条件为独立的尺度消费边。保留生产者的真实尺度和整数码，仅改变读者收到的尺度乘数。

对照生产端和消费端的尺度。将定倍率误差与提前反量化、前驱误配分开。

### 32　vision.input_quant

fault_injection/b3/service_visual_ops.py:28 e4m3fn_inputs

角色 image_patches。条件为图像编码调用可见。`vision.input_quant` 先核验输入有限，再将 FP32 中间值限制在 `[−448, 448]`，经 E4M3FN 舍入后转回原 dtype。限幅只改变超界值，区间内仍按 E4M3FN 的尾数精度舍入。权重和偏置保持原值。

比较函数输入与持久参数。四个聚合统计量相同时检查逐元素差值。

### 33　attention.paged_blocksize_tiling

fault_injection/b3/bindings/tiling.py:32 decode

角色 attention_key_mass。条件为解码，全局 FIA。复制同一请求的可见历史，分别用原页宽与 192 页宽组织私有页表并运行原生 FIA。

原页宽对照须与服务结果逐位相同。只在另一页宽产生差异时交付，短请求同值可跳过。

### 34　matmul.fused_cast_boundary

fault_injection/b3/service_matmul_ops.py:17 cast_boundary

角色 projection。条件为可重算的矩阵乘加。以真实偏置或尾段乘积作加数。比较 FP32 相加后转 BF16 与首段先转再加的结果。

仅当晚转与原生吻合且早转在 BF16 下恰差 1 ULP 时交付。此差值属于故障触发条件。

## 精准操作断点　标准行 35 至 39

### 35　attention.query_shape_tiling

fault_injection/b3/bindings/tiling.py:53 prefill

角色 attention_key_mass。条件为连续因果 Prefill。对连续因果预填按每段至多 91 行重算，逐行保留可见前缀。比较整段与分段的原生结果。

核对 FIA 或无压缩滑窗 MLA 的请求边界。相同值跳过，记录分段实际长度。

### 37　quant.rounding_bias

fault_injection/b3/primitives.py:147 fixed_floor

角色 projection。条件为可复算的动态量化输入。保持真实动态尺度，按可复算的码值把最近舍入改为向下取整。原生 QMM 读取新码。

核对负数、边界及未饱和样本的误差方向。不能据此概括所有硬件的默认规则。

### 38　comm.allreduce_quant.entry

fault_injection/b3/service_tp_operand.py:128 prepare

角色 tp_local_quant_sum。条件为TP 组存在真实 SUM。对进入 TP 求和的本地部分量做量化和反量化。通信拓扑、集合类型与成员不变。

比较局部加数及规约消费者。`prepare` 在分块时共享全局步长，填充区的非有限元素只在私有发送副本内置零。把本地误差与跨机器链路故障分开。

### 39　matmul.accumulation_range

fault_injection/b3/service_matmul_ops.py:79 cancellation

角色 matmul_inputs。要求有效行归属明确、矩阵可读且 K 为偶数。对实际 BF16 矩阵乘构造有限且相互抵消的操作数，使中间累加可能出现非有限值。

对比更高精度参考和原生输出，记录全部输入有限。内部寄存器与微指令次序不由外部结果确定。

## 精准操作断点　标准行 40 至 41

### 40　kv.misdirect.in_block

fault_injection/b3/service_kv_address.py:11 adjacent_write

角色 main_cache。条件为同页合法目标槽。按真实物理槽找到同页合法的另一目标，使本次更新模拟线性地址精度损失后的混叠。

查源与目的槽、页代和同一读者。确认没有跨请求越权，读后原址恢复。

### 41　kv.tail_corruption

fault_injection/b3/service_tail.py:33 TailLease.__init__

角色 main_cache。条件为物理页尾列已发布。校验槽视图和池共享存储，在真实 KV 已发布的合法尾列原址清零，由原生核读取后恢复。

记录页归属、尾列范围与读前后摘要，核对其余字节不变。无越界地址访问。

### 先验证地址，再解释数值

对于物理槽操作，保存写入地址、可见读者和恢复后的摘要。源与目标若属于同一对象的不同视图，先查别名。检查请求号、页代、行长、合法槽、尾列与填充边界。

> 真实内存访问保持在已分配的合法范围内。记录异常的可见后果以及与物理故障的边界。

## 通用操作的调试对照

| 通用操作 | 作用位置 | 如何核验 |
| --- | --- | --- |
| effect.repeat | 从已生成片段找可续词，在合法候选上补充分数并控制分差。 | 用长段落比较循环长度、连续重复次数和正文范围。 |
| effect.garbled | 改变合法内容词元的竞争分布，保留原生停止条件和通道边界。 | 观察碎片、替换符及语义断裂。单纯截断需单独统计。 |
| effect.rare_char | 按 tokenizer 筛出可逆的单词元汉字，排除近期已经使用的候选。 | 分别核对入池、加分、原生选中与最终文本出现。 |
| effect.output_degrade | 重排头部四个候选的竞争关系，保留第五名的边界。 | 固定采样配置，用有参考答案或格式约束的问题做前后对照。 |
| effect.script_mix | 结合汉字上下文，在合法边界提高异文候选得分。 | 按文字类别统计正文中的混写，核对工具参数没有改写。 |
| effect.script_mix.hangul | 在符合条件的续写位置选择韩文候选。 | 比较韩文字符数量和位置，排除原文已有内容。 |
| effect.script_mix.cyrillic | 使用当前词表内的西里尔文字候选参与竞争。 | 分别检查候选、选中 ID 与正文字符。 |
| effect.nan | 在采样边界构造真实 NaN，作用域固定为 generation。 | 检查非有限计数、原生响应和卸钩。投机路径先做只读能力预检。 |

### 如何选择观测点

检查一条带思考的会话和一条裸生成请求。比较同一代内分数、ID、返回正文及清理后输出。对随机采样同时保存采样参数与生成步号。

精确函数路径可从索引按 effect_ 或规范名检索。

## 模型清单、镜像与硬件的验证范围

五份正式清单位于 models/，文件名为下表标识加 .model.json。六组 A2/A3 无卡预检解析出相同数量的方案候选。实例发现还要满足运行参数、读边、有效行和授权条件。

| 正式清单 | 模型及路径 | 候选数 | 运行时确认 |
| --- | --- | --- | --- |
| q4 | Qwen4 W4A8 | 42 | 核对动态量化分支、QSA 分页、GDN 状态及视觉卷积。 |
| q4_bf16 | Qwen4 BF16 | 32 | 核对浮点投影、专家和视觉入口。仅整数量化码类操作要求量化子层。 |
| v41 | DeepSeek V4.1-Flash W4A8 | 43 | 检查 MLA 联合布局、逻辑专家和实际通信分支。 |
| muse15_bf16 | Muse Glimmer 1.5 BF16 | 30 | 区分全局 FIA 和局部注意力，视觉线性首读为 ln_pre。 |
| muse15_w8a8 | Muse Glimmer 1.5 W8A8 | 40 | 按目标投影核验码域、尺度与偏移，结合分页 KV。 |

### 0.32 和 0.35 如何共用一份清单

读取实际 vLLM 与 vllm_ascend 的源码签名和 patch 覆写链。识别当前 Runner、投影方法、采样器、硬件能力及通信拓扑。元数据摘要用于审计。加载器从清单原始字节计算并固定摘要。若配置提供 `model_sha256`，该值必须与计算结果一致。

### A5 覆盖到什么程度

三组无卡模拟分别执行 88、88 和 120 个周期，共 296 例，涉及 17 个操作。模拟包含 MXFP8、MXFP4、动态 FP8、低精缓存与注意力、专家通信及局部规约。物理 A5 执行次数为 0，设备到货后还需核验真实核、性能与恢复。

| 核验类型 | 镜像或镜像组 | 回执 |
| --- | --- | --- |
| 无卡预检 | 0.32、0.35、Qwen4 专用镜像，各覆盖 A2 与 A3 | 6 组，均有五份清单的候选。 |
| A5 模拟 | v0.30.0.post2-a5 | 88 个周期 |
| A5 模拟 | v0.32.0rc1-a5 | 88 个周期 |
| A5 模拟 | v0.35.0rc1-a5 | 120 个周期 |

依据为正式清单、checks/preflight.json 与 checks/a5.json。候选数、模拟周期和实机通过数分别计量。

## DeepSeek V4.1 的专家路由与容量

黄区 87 实机签认。DeepSeek V4.1-Flash-1214-w4a8 运行于 die 8 至 15，镜像 v0.35.0rc1-a3，DP2×TP4 / EP8。原生双前端 api_server_count=2，保留默认前缀缓存与异步调度。

### 融合 MegaMoE 验收通过 34/34 项

| 操作 | 实测与判据 |
| --- | --- |
| 第 13 行　路由舍入 | enable_fused_mc2=2。双入口命中 40/40，8 个秩均记录 cann_mega_moe 首读。 |
| 第 7 行　专家容量 | 8 秩按预期返回 FUSED_SOURCE_UNEXPOSED，业务 HTTP 200。该项验证容量读边在融合核内，未计作容量注入命中。 |
| 第 2 行　整数权重 | pfi_weight_rq_bias 以 64 KiB 流式写入，snapshot_bytes_held=0。停注时双前端均返回 HTTP 503，RESTART_REQUIRED 隔离通过。 |

### 非融合 AlltoAllV 与 MC2 两条分支均通过

enable_fused_mc2=0。表中两列使用改变次数 / 调用次数，最右列相加的是有效命中次数。两种命令端均得到 failed=0、rejected=0。

| 操作 | 入口 | AlltoAllV | MC2 | 总命中 |
| --- | --- | --- | --- | --- |
| 专家容量 | dcat | 40/40 | 65/142 | 105 |
| 专家容量 | dcatpfi-registry | 32/34 | 71/122 | 103 |
| 路由舍入 | dcat | 16/16 | 36/36 | 52 |
| 路由舍入 | dcatpfi-registry | 24/24 | 30/30 | 54 |

容量操作 moe.expert_overflow 的 AlltoAllV 回执包含 non_self_inverse.witness。dcat 的 MC2 组在 16 并发解码下调用 142 次，65 次发生改变。容量清理 recovery_proven=true。路由操作 moe.router_round 与容量操作停注后均为 8 秩归零。

数据来源为黄区 87 实机正式签认。原始回执归档于黄区隔离验收机。

## Muse 全权重与宿主打包态签认

黄区 87 实机签认。Muse Glimmer 1.5 30B BF16 全部 52 层运行于 die 8 至 11，v0.32.0rc1-a3，TP4，每秩 8Q 对 1KV。使用双 API 前端，保留 prefix-caching、async-scheduling 和 chunked-prefill。30/30 项全部通过。

### 第 33 行的全局 FIA 页宽对照

| 请求 | 实际观察 | 如何解释 |
| --- | --- | --- |
| 3,500 token | 原页宽与对照结果相同，正常跳过。 | 保留同值记录，不人为添加扰动。 |
| 4,801 token 与 8 步解码 | dcat 命中 241 次，dcatpfi-registry 命中 248 次。 | 检查两组独立回执。failed=0，rejected=0，停注后 4 秩归零。 |
| 全局层覆盖 | 第 3、7、11、15、19、23、27、31、35、39、43、47、51 层。 | 13/13 个全局 FIA 层全部命中。层数和调用次数分别统计。 |

### 第 12 行在 A3 在线重载

lm_head.vocabulary_collapse 的 snapshot_bytes_held=0，按 64 KiB 原址写入。停注调用原生 reload_weights() 成功，disable_rc=0。另有第 14、28、40、41 行分页操作与第 35 行查询分段均通过。

### 通用操作与跨线互斥

effect.repeat 与 effect.nan 分别完成启用、采样、清理与同实例切换。活跃期间跨线互斥，全组确认停注后可再次选择操作。

### ToolRepository 场景 1 打包态冒烟

宿主 dcat 与 precision_fi 采用同级布局。54 段、162 条动作静态对账及 export-cfe 对账通过。norm.output_gain 命中 1,664 次，effect.repeat 复读生效并在 clean 后恢复，冒烟动作均为 RC=0。

数据来源为黄区 87 实机正式签认。原始模型与宿主回执归档于黄区隔离验收机。

## 图像请求如何通过真实视觉投影

124 实机使用原生 /v1/chat/completions 图文请求，在默认、显式单前端及双前端配置下保留前缀缓存和异步调度。同一步合批最多记录 4 个请求，覆盖容器与宿主入口。

| 模型 | 投影 | 窗口 | 精准闭环 | 逐秩命中 | 聊天 HTTP 200 |
| --- | --- | --- | --- | --- | --- |
| Qwen4 W4A8 全权重 | Conv3d | 6 | 16 | 86 | 101 |
| Muse BF16 八层样板 | Linear | 1 | 4 | 42 | 33 |
| 总计 | 两类入口 | 7 | 20 | 128 | 134 |

失败、拒绝和清理后残留挂钩均为 0。命中按参与秩求和，聊天成功按响应计数。Muse 线性入口没有卷积填充操作。四维 Conv2d 另在 CPU 上完成真实 msProbe 观测。

### 真实操作数与首读者

| 输入 | 投影调用 | 下一处读取 |
| --- | --- | --- |
| 二维或单批三维 | F.linear 使用补丁矩阵和本次权重、偏置。 | Muse 的 vision_encoder.conv1_linear 由 ln_pre 读取。 |
| 四维 NCHW | F.conv2d 保留通道、步幅、分组及输出网格。 | 按清单读取位置加法或首个视觉归一化。 |
| 五维 NCTHW | F.conv3d 在实际空间网格上读取补丁，保留时间轴。 | Qwen4 的 visual.patch_embed.proj 先由 visual.position_add 消费。 |

### msProbe 的透明观测

可配合 L0、L1 或 mix。模块边界保留原输入与持久参数，函数边界记录本次实际操作数。输出恢复到入口 dtype。仅凭模块参数不变无法排除函数实参改变。核对真实图片、编码缓存和首次 Prefill。

数据来自 matrix.csv、cycles.csv 和 checks/conv2d-msprobe.json。两类服务样本与独立 CPU 验证分列。
