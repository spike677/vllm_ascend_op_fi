# 精度故障注入使用说明

## 1 5分钟上手

先由管理员完成第2章的安装与启动。需要dcat、curl、jq及Python 3.10以上；Python还须满足配套产品依赖。“5分钟”表示操作路径，不保证运行时长。rank是并行Worker的编号，本组合有0、1两个rank；audit用于核对会话和资源清理状态；owner表示注入会话的归属。

开始前：服务须为文本配置、TP2（两卡张量并行）、eager（逐算子执行）；非流式，max_tokens只能为1、4或8。token是模型生成的序列单位；一次仅开启一个故障。本例发送同一题目的4 token、8 token请求。设置USAGE_DIR为本使用包解压目录的绝对路径，SERVICE_PORT为管理员提供的实际端口。控制请求和业务请求在能访问同一回环地址的环境中执行。

下列完整命令与包内scripts/quickstart.sh逐字一致。可整块复制，或设置变量后运行该脚本。失败会停止，保留输出目录；若已注入，按第8章处理，不要重跑整段覆盖状态。

```bash
#!/usr/bin/env bash
set -euo pipefail
: "${USAGE_DIR:?请设置使用包解压目录的绝对路径}"
: "${SERVICE_PORT:?请设置管理员提供的服务端口}"
export SERVICE_URL="http://127.0.0.1:$SERVICE_PORT"
export DCAT_B3_URL="$SERVICE_URL"
EXAMPLE_REQUESTS="$USAGE_DIR/examples"
NAME=weight.requant_bias
OUT="$PWD/demo-weight-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$OUT"
trap 'printf "操作中止，原件保留在 %s；若已注入，请按文档检查并 clean，不要重跑整个脚本。\n" "$OUT" >&2' ERR
for tool in dcat curl jq python; do command -v "$tool" >/dev/null; done
curl -fsS --max-time 30 "$SERVICE_URL/b3/readiness"
curl -fsS --max-time 30 -H 'Content-Type: application/json' \
  "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit-before.json"
python "$USAGE_DIR/scripts/check_audit.py" "$OUT/audit-before.json"
dcat "list fault"
dcat "show $NAME"
infer_stage() {
  local stage="$1" k
  for k in 4 8; do
    curl -fsS --max-time 300 -H 'Content-Type: application/json' \
      "$SERVICE_URL/v1/completions" \
      --data-binary @"$EXAMPLE_REQUESTS/requests/$NAME-$k.json" \
      -o "$OUT/$stage-$k.json" -w 'HTTP=%{http_code}\n'
    jq -e '.choices | type == "array" and length > 0' "$OUT/$stage-$k.json" >/dev/null
    jq '{status,reason,choices:[.choices[] | {index,text,finish_reason}]}' "$OUT/$stage-$k.json"
  done
}
infer_stage baseline
dcat "inject $NAME"
infer_stage fault
dcat "query $NAME"
dcat "clean $NAME"
infer_stage restored
python "$USAGE_DIR/scripts/compare_restored.py" "$OUT"
curl -fsS --max-time 30 -H 'Content-Type: application/json' \
  "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit.json"
python "$USAGE_DIR/scripts/check_audit.py" "$OUT/audit.json"
printf '操作完成，原件目录：%s\n' "$OUT"
```

预期顺序：readiness就绪、audit通过→list找到65个名字、show显示“权重量化偏移”→基线回答→inject退出0→故障回答变化、query计数增加→clean退出0→恢复核对两档均equal=true、audit通过。短回答finish_reason=length是正常截断。固定请求的16条实测全部发生回答变化，不表示任意问题必然答错。比较检查的是响应文字、finish_reason及返回的token_ids，不是完整logits。

## 2 使用范围、安装与连接

### 2.1 先确认这些限制

|项目|本版本的使用范围|
|---|---|
|硬件与软件|A2 910B4、Qwen3.8 W8A8；配套软件版本见附录|
|并行与执行|实机只验证TP2、eager；图模式、TP4实机、PP/DP/EP、MoE未验证|
|文本并发|文本实例max-num-seqs=1；组合实例为8。KV（注意力键值缓存）故障遇到多请求调度帧会跳过，不能据此承诺任意并发流量都命中|
|请求长度|本版本业务API仅接受非流式、max_tokens为1、4或8的请求；上下文容量由启动参数与机制共同约束|
|复现报告|同一机制先4 token、再8 token，保持题目、参数及调用顺序；稀疏选点与调用顺序有关|
|日常使用|可以换自己的题目，不要求每次先4后8；仍受上述API和容量限制|
|故障状态|同一实例一次开启一个机制；clean恢复注入状态，业务结果恢复另用相同请求检查|

### 2.2 环境匹配与兼容性

已验证组合：aarch64、A2 910B4、驱动25.5.0.b060、固件7.8.0.5.201、CANN 9.1.0、torch 2.10.0+cpu、torch_npu 2.10.0.post4、vLLM 0.26.0（发行元数据0.26.0+empty）、vLLM-Ascend 0.26.0rc1、Qwen3.8-27B W8A8、TP2、eager。镜像名称不是兼容依据，要核对实际安装内容与模型制品。

四项依赖原生库：projection.input_buffer_swap、attention.destination_misdirect、kv.tail_corruption使用libdcat_postwrite.so；comm.allreduce_quant.native使用libb3_hccl_quant.so。其余61项不需要编译，但仍依赖vLLM/vLLM-Ascend源码、torch_npu算子及参数、Worker接口和KV布局，不能视为跨版本通用。

|环境变化|Python/张量层61项|原生库4项|
|---|---|---|
|仅镜像名称不同，实际内容相同|按实际组件、源码和模型身份核对；同版本号不等于相同内容|库及依赖字节也应相同，沿用对应组合的验证范围|
|只换CANN，其余组件不变|源码守卫可能仍通过；算子行为、消费与恢复须实测，不能仅凭版本推断可用|先核对新CANN的ABI（应用二进制接口），重新构建并验证受影响路径；现包不授予新组合资格|
|换torch_npu|算子名称、签名或行为可能改变，需要适配与实测|重新核对依赖、构建与运行结果|
|换vLLM或vLLM-Ascend|受影响源码守卫可能拒绝或初始化失败；未覆盖的接口变化也要核对，须做软件栈适配|除框架适配外，核对并按目标环境重建原生库、实测|

SHA校验只能证明文件字节与指定文件一致，不能证明二进制或语义兼容。CANN overlay仅将同一镜像的原文件只读挂回原路径，不是跨版本方案。910B3与910B4架构相同也不等于实测覆盖相同；不同驱动与CANN组合须由管理员按对应版本的官方兼容表确认，再完成现场验证。

管理员先在实际服务容器内运行代码包scripts/check_environment.sh。脚本只读架构、驱动/固件安装记录、CANN安装版本、Python包版本元数据及两个原生库SHA，不导入设备模块、不加载原生库、不打开设备。任一不一致或未取得均返回非零；它不能核验模型、TP/eager配置或替代源码守卫与实际推理验收。

```bash
: "${CODE_DIR:?请设置代码包解压目录的绝对路径}"
bash "$CODE_DIR/scripts/check_environment.sh"
```

驱动或固件版本文件在容器中不可见时，不要填猜测值；由管理员只读挂入宿主实际version.info，再用--driver-version-file和--firmware-version-file指定。CANN自动定位使用当前ASCEND_HOME_PATH或ASCEND_TOOLKIT_HOME；无法唯一确定时，以--cann-version-file指定当前实际安装记录。--native-dir应指向本次实际准备加载的库目录；默认检查包内native目录。加--json可保存逐项来源与结果。

list/show的实际边界：首次调用触发或读取bootstrap初始化结果。初始化中可逐项捕获的守卫拒绝会使list显示“当前环境不适用”，但list不打印原因；show读取首个rank的原因，完整各rank结果在详情JSON。部分全局安装守卫会使初始化整体失败，无法返回完整列表。postwrite的路径/SHA在初始化核对，真正加载及符号检查在inject执行；因此list显示“可用”仍可能在inject时失败。HCCL预加载检查在初始化执行；缺库/SHA或未预加载可逐项标为不适用，缺失符号等未转换异常可能导致初始化失败。不要把“可用”当作完整的跨版本兼容结论。

### 2.3 安装与连接

1. 使用包与代码包配套交付。两个ZIP和各自.sha256文件从同一发布目录下载（入口见第9章），先执行sha256sum -c对应.sha256，再解压到新目录；各目录内执行sha256sum -c SHA256SUMS。使用包包含文档、固定请求和辅助脚本；管理员还需要代码包安装服务与命令。详细安装和启动顺序见代码包README及docs/merge-note。

安装需要与附录一致的推理环境，产品wheel不会自动提供torch、torch_npu、vLLM、CANN、模型或正式dcat。先检查Python、pip、curl、jq、unzip和sha256sum；缺少命令由管理员按操作系统安装。模型使用只读目录。缺少Python依赖时，按代码包runtime-requirements.json准备同版本离线依赖或使用已验证镜像，不能随意升级到最新版本。

产品原件包含三个基础wheel和一个覆盖wheel，必须先装基础，再装覆盖；不要把四个wheel放一起无序安装。管理员设置CODE_DIR为代码包解压目录、INSTALL_WORK为尚不存在的解压目录，执行：

```bash
: "${CODE_DIR:?请设置代码包解压目录的绝对路径}"
: "${INSTALL_WORK:?请设置新的产品解压目录}"
bash "$CODE_DIR/scripts/install_product.sh"
```

安装通过后，管理员按合入说明接入dcat，选择文本或组合服务。文本用于目录标为text的项；组合用于vision、b8、8k和communication。两类服务都用TP2、eager、8192上下文；文本最多同时调度1个序列，组合为8个并启用视觉塔。不同配置使用独立端口，所有控制和请求必须连到本次服务。需要自行启动时按代码包合入说明第4章填写变量并执行命令；不要直接照搬端口或模型路径。

2. 确认dcat已经包含本功能。执行以下命令，列表中应能找到第4章的全部65个名字；dcat还可以包含其他功能。没有这些名字时联系产品集成者完成安装。

```bash
dcat "list fault"
dcat "show weight.requant_bias"
```

3. 设置控制地址并检查。以下命令在能够访问服务的同一环境中执行，SERVICE_PORT取管理员提供的实际端口。控制连接使用本机回环，业务请求也在此环境中发出；容器端口与宿主映射端口不要混用。

```bash
: "${SERVICE_PORT:?请设置实际服务端口}"
export DCAT_B3_URL="http://127.0.0.1:$SERVICE_PORT"
export SERVICE_URL="$DCAT_B3_URL"
curl -fsS "$DCAT_B3_URL/b3/readiness"
curl -fsS -H 'Content-Type: application/json' \
  "$DCAT_B3_URL/b3/control" -d '{"action":"audit"}'
```

预期服务就绪，两个rank都返回审计结果，owner为空、资源归零。若地址错误或有其他会话在使用，先按第8章处理。此后所有故障操作统一使用dcat，不需要另选命令入口。

## 3 使用自己的请求与恢复检查

### 3.1 用自己的题目

先用新的OUT目录保存一份请求JSON，再用同一文件跑baseline、fault和restored。SERVICE_URL沿用第2章；请求model必须与服务的served-model-name一致，配套示例为acceptance。不要每个阶段重写prompt。日常请求可以直接选择8 token；只有复现报告时才必须按4→8顺序。以下以已经启动的文本服务为例：

```bash
: "${OUT:?请设置新的结果目录}"
mkdir -p "$OUT"
cat > "$OUT/my-request.json" <<'JSON'
{"model":"acceptance","prompt":"Sort these integers: 91, 17, 63, 4, 28. Reply only with the sorted list.","max_tokens":8,"temperature":0,"seed":42,"stream":false,"return_token_ids":true}
JSON
STAGE=baseline
curl -sS -H 'Content-Type: application/json' \
 "$SERVICE_URL/v1/completions" --data-binary @"$OUT/my-request.json" \
 -o "$OUT/my-$STAGE.json" -w 'HTTP=%{http_code}\n'
jq '{status,reason,choices}' "$OUT/my-$STAGE.json"
```

之后inject，把STAGE改为fault重发；query、clean后改为restored重发。比较生成文字、finish_reason、可用的token_ids；短截断不能独自证明答案错误。采样噪声用包内已审定的非零温度，其他固定演示通常temperature=0、seed=42。自己的题目可能不显著变化，可先用目录推荐题验证命中，再做长上下文或其他问题的研究；不要为看效果绕过本版1/4/8 token门禁。

第4章的“瞬时”指在算子调用中作用、随后按生命周期还原，不表示只作用一次。开关仍保持到clean；“持久”指权重或KV区域需要追踪原字节、真实消费者与恢复，不能用简单卸载hook代替clean。
### 3.2 特殊服务配置

视觉：先设置NAME为已选的视觉公开名，USAGE_DIR为使用包解压目录，EXAMPLE_REQUESTS="$USAGE_DIR/examples"，OUT为新的结果目录。用示例请求包图片请求，调用 /v1/chat/completions，显示choices[].message.content。每次curl之前调用POST /reset_encoder_cache；三个阶段的4/8共六次请求都要重置，不能只在首次重置。若重置失败停止该项。

```bash
REQUEST4="$EXAMPLE_REQUESTS/requests/$NAME-4.json"
REQUEST8="$EXAMPLE_REQUESTS/requests/$NAME-8.json"
STAGE=baseline
curl -fsS -X POST "$SERVICE_URL/reset_encoder_cache"
curl -sS -H 'Content-Type: application/json' "$SERVICE_URL/v1/chat/completions" \
  --data-binary @"$REQUEST4" -o "$OUT/$STAGE-4.json" -w 'HTTP=%{http_code}\n'
jq '{status,reason,choices:[.choices[]? | {index,text:.message.content,finish_reason}]}' "$OUT/$STAGE-4.json"
```

随后再重置并发送REQUEST8。B8：每阶段发两次八题批量请求，第一次max_tokens=4，完成后第二次max_tokens=8；不得改为八条串行单题，核对实际合批与query消费。按choice index对齐八题。8K：使用包内跨4096位置的长prompt，保持8192容量。通信：使用已配置通信能力的组合实例，检查两个rank都命中真实通信；不能以单rank模拟替代。

### 3.3 恢复核对与审计

clean后按choice index比较baseline/restored的text（视觉为message.content）、finish_reason以及接口实际提供的token_ids。4与8两档分别比较，B8每档八题逐条比较。视觉未返回token_ids时不宣称token-ID逐位一致。使用包中的离线脚本执行恢复核对与审计；缺字段、缺rank或结果不一致均返回非零退出码：

```bash
python "$USAGE_DIR/scripts/compare_restored.py" "$OUT"
curl -fsS --max-time 30 -H 'Content-Type: application/json' "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit.json"
python "$USAGE_DIR/scripts/check_audit.py" "$OUT/audit.json"
```

audit须两rank都有结果，owner为空、active_hooks/kv_leases/method_pins/snapshots/native_regions/hccl_state/hccl_buffer_bytes/pending归零，recovery_required=false。常驻dispatcher安装不算活跃故障残留。用clean回执顶层audit判断清理后状态，不能误用清理前快照。此响应比较不等于完整logits逐位恢复；后者需独立测量原件，所列响应验证没有执行。

### 3.4 返回码与异常处理

|返回|含义|处理|
|---|---|---|
|0|控制操作完成|继续下一阶段；clean后仍核对恢复响应与审计|
|4|契约拒绝|查看拒绝码；所有rank未改动且service_healthy时可继续；不要接管其他owner|
|5|内部错误或恢复未证实|保留JSON、服务日志、rank审计；查看recovery_required和暂停原因|
|recovery_required=true|状态不再可信，服务隔离|停止业务流量，不重复inject；按产品提示进行安全clean，无法完成则重启专用实例；重启另记，不能记为clean通过|

超时或卡死不自动重放算子、不改原件，不凭health存活推断权重或KV已恢复。仅停止本任务实例；设备释放和隔离撤销由服务管理员执行。配置启动进程exit1与上述dcat返回码不同。


## 4 按现象选择故障

### 4.1 先选现象

|想观察的现象|可选公开名|如何判断|
|---|---|---|
|NaN/Inf或结构化非有限结果|activation.nan/inf、logits.nan/inf、kv.nan、projection.nonfinite；kv.misdirect.in_block/cross_block也实测为非有限|看NONFINITE_RESULT与query消费；不是看正常答案是否改变，普通HTTP错误不算|
|乱码或严重文本扰动|weight.zero/random、activation.random、logits.random|这些项有回答变化证据；是否乱码须看保存的文字，本次没有统一“乱码率”，不能把回答变化率叫乱码率|
|答案偏离|weight.requant_bias、mlp.contribution_loss、norm.output_gain、quant.saturation|用同一道题比较；截断答案不同不自动等于答错|
|轻微数值偏差|activation.precision、vision.compute_precision、kv.key_quant.*|精度类可用于此目的，但本版本固定配方并非轻微效果保证；短文本不变时另做数值测量。所列实测未测NLL/PPL|

### 4.2 65项能力目录

每项效果以16条固定请求的实测结果表示；回答变化不自动等于回答错误。非有限项返回结构化状态。不同题目和输出长度可能产生不同结果，推荐题用于复现示例。

精确请求在示例请求包的requests目录，每项为“公开名-4.json”和“公开名-8.json”。长前缀、图片与八题批量请求请直接使用文件，不要按下表简称重写。text为文本配置，其余配置使用组合服务。

kv.key_quant.int4.*的有效量化整数范围为[-7,7]，公开名按有效精度称int4；pre变体使用旋转前尺度，允许旋转后饱和。故障token/s取关闭logits采集时的实测值，统计方法见第7章。

|公开名与中文名|对象与生效方式|配置|实测结果（16条）|推荐演示题|故障token/s|库行|
|---|---|---|---|---|---|---|
|weight.requant_bias<br>权重量化偏移|全注意力输出投影<br>持久权重|text|实测：回答变化 16/16|解释天空为什么蓝|2.203|2|
|weight.sign_corruption<br>权重符号翻转|全注意力输出投影<br>持久权重|text|实测：回答变化 16/16|解释天空为什么蓝|2.184|2|
|activation.swiglu_precision<br>激活精度降低|SwiGLU 输出<br>瞬时|text|实测：回答变化 6/16|解释天空为什么蓝|2.017|3|
|rope.position_clip<br>位置索引截断|旋转位置编码调用点<br>瞬时|8k|实测：回答变化 2/16|长前缀＋整数排序91、17、63、4、28|1.809|6|
|projection.input_attenuation<br>投影输入衰减|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.937|7|
|mlp.contribution_loss<br>MLP 贡献丢失|MLP 输出<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|2.133|7|
|quant.saturation<br>量化饱和|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.662|9|
|quant.batch_scale_crowding<br>批内尺度挤压|动态量化投影<br>瞬时|b8|实测：回答变化 16/16|八题批量（含离群长题）|10.462|10|
|quant.scale_overestimate<br>量化尺度偏大|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.851|10|
|quant.activation_requant<br>激活重量化|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.701|11|
|lm_head.vocabulary_collapse<br>词表权重坍塌|词表投影<br>持久权重|text|实测：回答变化 3/16|整数排序91、17、63、4、28|1.935|12|
|kv.key_quant.int4.token_post<br>Key 整数量化 int4.token_post|全注意力缓存<br>持久KV|text|实测：回答变化 9/16|解释天空为什么蓝|1.985|14|
|kv.key_quant.int4.head_post<br>Key 整数量化 int4.head_post|全注意力缓存<br>持久KV|text|实测：回答变化 8/16|解释天空为什么蓝|2.007|14|
|kv.key_quant.fp8_coarse.token_post<br>Key 浮点量化 fp8_coarse.token_post|全注意力缓存<br>持久KV|text|实测：回答变化 8/16|解释天空为什么蓝|1.949|14|
|kv.key_quant.fp8_coarse.head_post<br>Key 浮点量化 fp8_coarse.head_post|全注意力缓存<br>持久KV|text|实测：回答变化 12/16|解释天空为什么蓝|1.972|14|
|kv.key_quant.int4.token_pre<br>Key 整数量化 int4.token_pre|全注意力缓存<br>持久KV|text|实测：回答变化 6/16|解释天空为什么蓝|1.938|14|
|kv.key_quant.int4.head_pre<br>Key 整数量化 int4.head_pre|全注意力缓存<br>持久KV|text|实测：回答变化 10/16|解释天空为什么蓝|1.954|14|
|kv.key_quant.fp8_coarse.token_pre<br>Key 浮点量化 fp8_coarse.token_pre|全注意力缓存<br>持久KV|text|实测：回答变化 10/16|解释天空为什么蓝|1.930|14|
|kv.key_quant.fp8_coarse.head_pre<br>Key 浮点量化 fp8_coarse.head_pre|全注意力缓存<br>持久KV|text|实测：回答变化 11/16|解释天空为什么蓝|1.917|14|
|attention.alias_write_loss<br>别名写入丢失|全注意力后端<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|2.141|15|
|vision.compute_precision<br>视觉计算精度降低|视觉 Conv3d<br>瞬时|vision|实测：回答变化 14/16|包内图片＋原提问|2.030|16、20、32|
|vision.spatial_padding<br>视觉填充偏移|视觉 Conv3d<br>瞬时|vision|实测：回答变化 16/16|包内图片＋原提问|1.609|17|
|vision.output_gain<br>输出放大|视觉 Conv3d<br>瞬时|vision|实测：回答变化 14/16|包内图片＋原提问|1.995|17|
|norm.output_gain<br>输出放大|注意力前后归一化<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|2.053|18|
|lm_head.accumulation_precision<br>累加精度降低|词表投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.941|19|
|projection.input_buffer_swap<br>输入缓冲区替换|残差输入投影<br>瞬时|text|实测：回答变化 14/16；非有限值 2/16|解释天空为什么蓝|1.029|20|
|vision.operand_quant<br>视觉操作数量化|视觉 Conv3d<br>瞬时|vision|实测：回答变化 12/16|包内图片＋原提问|2.027|20|
|weight.scale_corruption<br>权重尺度损坏|全注意力输出投影<br>持久权重|text|实测：回答变化 16/16|解释天空为什么蓝|2.174|21|
|rope.position_row_swap<br>位置行错位|旋转位置编码调用点<br>瞬时|text|实测：回答变化 2/16|复述口令ZEBRA-7319|2.091|22|
|projection.nonfinite<br>投影非有限值|末层 MLP 输出投影<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|23|
|sampling.noise_bias<br>采样噪声偏置|采样器<br>瞬时|text|实测：回答变化 10/16|解释天空为什么蓝|2.122|24|
|attention.destination_misdirect<br>注意力目标缓冲区错误|全注意力后端<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.911|26|
|attention.denominator_proxy<br>注意力输出衰减|全注意力后端<br>瞬时|text|实测：回答变化 10/16|解释天空为什么蓝|2.120|28|
|norm.variance_over<br>归一化方差偏大|注意力前后归一化<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|2.055|30|
|norm.variance_under<br>归一化方差偏小|注意力前后归一化<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.995|30|
|quant.scale_transfer_corruption<br>量化尺度传递错误|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.844|31|
|quant.requant_path<br>重量化路径错误|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.700|31|
|vision.input_quant<br>视觉输入量化|视觉 Conv3d<br>瞬时|vision|实测：回答变化 10/16|包内图片＋原提问|2.032|32|
|quant.rounding_bias<br>舍入偏置|动态量化投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.703|37|
|comm.allreduce_quant.entry<br>通信精度降低（通信入口）|TP 通信缓冲区<br>瞬时|communication|实测：回答变化 16/16|解释天空为什么蓝|1.059|38|
|comm.allreduce_quant.native<br>通信精度降低（原生HCCL）|TP 通信缓冲区<br>瞬时|communication|实测：回答变化 16/16|解释天空为什么蓝|1.120|38|
|matmul.accumulation_range<br>累加范围受限|本地列切分投影<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.573|39|
|kv.misdirect.in_block<br>KV 写入错位|全注意力缓存<br>持久KV|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|40|
|kv.misdirect.cross_block<br>KV 写入错位|全注意力缓存<br>持久KV|text|实测：非有限值 16/16|长前缀＋解释天空为什么蓝|不适用（非有限）|40|
|kv.tail_corruption<br>KV 尾部损坏|全注意力缓存<br>瞬时|text|实测：回答变化 2/16|解释天空为什么蓝|1.983|41|
|weight.bitflip_sign<br>权重符号位翻转|全注意力输出投影<br>持久权重|text|实测：回答变化 6/16|解释天空为什么蓝|2.176|通用|
|weight.zero<br>权重置零|全注意力输出投影<br>持久权重|text|实测：回答变化 16/16|解释天空为什么蓝|2.192|通用|
|weight.random<br>权重随机值|全注意力输出投影<br>持久权重|text|实测：回答变化 16/16|解释天空为什么蓝|2.183|通用|
|weight.precision<br>权重精度降低|全注意力输出投影<br>持久权重|text|实测：回答变化 6/16|解释天空为什么蓝|2.197|通用|
|activation.bitflip_sign<br>激活符号位翻转|归一化与 SwiGLU 激活<br>瞬时|text|实测：回答变化 6/16|解释天空为什么蓝|1.630|通用|
|activation.bitflip_exponent<br>激活指数位翻转|归一化与 SwiGLU 激活<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|activation.zero<br>激活置零|归一化与 SwiGLU 激活<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.787|通用|
|activation.nan<br>激活NaN|归一化与 SwiGLU 激活<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|activation.inf<br>激活正无穷|归一化与 SwiGLU 激活<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|activation.random<br>激活随机值|归一化与 SwiGLU 激活<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.558|通用|
|activation.precision<br>激活精度降低|归一化与 SwiGLU 激活<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|1.528|通用|
|kv.bitflip_sign<br>Key符号位翻转|全注意力缓存<br>持久KV|text|实测：回答变化 2/16|解释天空为什么蓝|1.899|通用|
|kv.bitflip_exponent<br>Key指数位翻转|全注意力缓存<br>持久KV|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|kv.zero<br>Key置零|全注意力缓存<br>持久KV|text|实测：回答变化 14/16|解释天空为什么蓝|1.966|通用|
|kv.nan<br>KeyNaN|全注意力缓存<br>持久KV|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|kv.random<br>Key随机值|全注意力缓存<br>持久KV|text|实测：回答变化 16/16|解释天空为什么蓝|1.941|通用|
|kv.precision<br>Key精度降低|全注意力缓存<br>持久KV|text|实测：回答变化 7/16|法语翻译（quick brown fox句）|1.903|通用|
|logits.nan<br>logitsNaN|logits<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|logits.inf<br>logits正无穷|logits<br>瞬时|text|实测：非有限值 16/16|解释天空为什么蓝|不适用（非有限）|通用|
|logits.random<br>logits随机值|logits<br>瞬时|text|实测：回答变化 16/16|解释天空为什么蓝|2.173|通用|

## 5 推理配置故障

配置故障不属于65个运行时公开名。实验用原模型只读副本或启动覆盖参数，恢复靠原配置重启。第1、8行证据见测试报告第5章，原件标识见附录。

|库行|构造方法|实际结果或预期|分类与恢复|
|---|---|---|---|
|1|--hf-overrides覆盖text_config.rope_parameters：YaRN factor=4、original_max_position_embeddings=4096，保留M-RoPE字段|实测16条请求中4条回答变化|效果偏离；撤销覆盖、原配置重启，16条choices恢复|
|8 PCP|--prefill-context-parallel-size 2|实测启动exit1；PCP is not supported by vLLM Ascend，要求PCP=1|启动失败；改回1并重启|
|8 DCP|--decode-context-parallel-size 2，TP2、KV heads=4|实测启动exit1；TP2必须大于总KV heads4的约束不满足|启动失败；DCP改回1，原配置重启后16条恢复|
|4|在独立校准工作区换用分布失配校准集，重新生成量化制品，保留原制品|未实测；预期量化误差和模型评测偏离，需同数据集配对比较|仅方法；恢复原量化制品并重启，不能在线clean|
|36|依据厂商支持的BIOS配置规范，在专用测试机配置副本中选择与基线不同的可恢复设置|未实测；先确定具体参数与预期指标，不能把任意BIOS变化当作精度故障|仅方法；恢复基线设置并按规范重启、校验|
|5|库行描述GPT-NeoX的RoPE能力缺失，是功能缺失而非可注入的数值故障|Qwen3.8不属于该模型与缺失路径|本组合不适用，不构造无目标写入|
|29|依赖310P硬件语义；本组合是A2 910B4|本版本不复现310P硬件本身；命名机理代理未纳入本版本|不适用；未来代理需独立命名与证据|

第8行启动拒绝不证明V4公共8恢复索引故障已实现；第13行MoE路由属于V4路线，本版本 Qwen不包含该路径。


### 5.1 第1、8行可复制命令

在单独的配置实验实例操作，先停止本任务原服务并保留日志，确认端口已释放。MODEL_DIR设为只读模型目录，LOOPBACK_HOST设为127.0.0.1，SERVICE_PORT设为本实验端口，OUT设为新的输出目录；环境沿用管理员提供的服务环境。以下复现配置实验的普通推理服务，不安装注入扩展、不与在线故障叠加。每次在前台执行一条启动命令，结束时Ctrl+C并等进程退出，再启动下一条。

```bash
: "${MODEL_DIR:?请设置只读模型目录}"
: "${SERVICE_PORT:?请设置本实验端口}"
: "${OUT:?请设置新的输出目录}"
export LOOPBACK_HOST=127.0.0.1
mkdir -p "$OUT"
BASE_ARGS=(--model "$MODEL_DIR" --served-model-name acceptance
 --host "$LOOPBACK_HOST" --port "$SERVICE_PORT"
 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2
 --distributed-executor-backend mp --enforce-eager
 --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill
 --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs 1
 --mm-processor-cache-gb 0 --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code
 --limit-mm-per-prompt '{"image":0,"video":0}')
# 先用原配置建立基线；按原件请求采集完后Ctrl+C。
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}"
```

第1行覆盖参数（JSON完整保留M-RoPE字段）：

```bash
ROPE_OVERRIDE='{"text_config":{"rope_parameters":{"rope_type":"yarn","factor":4,"original_max_position_embeddings":4096,"mrope_interleaved":true,"mrope_section":[11,11,10],"partial_rotary_factor":0.25,"rope_theta":10000000}}}'
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}" \
 --hf-overrides "$ROPE_OVERRIDE"
```

停止故障实例后恢复第1行：不传hf-overrides，原配置重启；用与基线完全相同的请求核对恢复。

```bash
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}"
```

第8行两种启动负例分别执行，不要把它们合在一条命令；在本组合预期启动失败。日志原样保存：

```bash
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}" \
 --prefill-context-parallel-size 2 > "$OUT/row8-pcp.log" 2>&1
echo "PCP启动退出码=$?"
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}" \
 --decode-context-parallel-size 2 > "$OUT/row8-dcp.log" 2>&1
echo "DCP启动退出码=$?"
```

第8行恢复：显式PCP=1、DCP=1启动，再跑原配置请求。不要用dcat clean恢复启动参数。

```bash
python -m vllm.entrypoints.openai.api_server "${BASE_ARGS[@]}" \
 --prefill-context-parallel-size 1 --decode-context-parallel-size 1
```

以上命令是归档配置实验的参数化操作说明；本次只修订文档，没有再启动模型。换软件版本后需重新确认启动拒绝规则。

## 6 MindSpeed-LLM训练配置故障

复制官方脚本，每次只改一项，日志和--data-cache-path使用独立目录，不写checkpoint；恢复时用原脚本重新运行。

|序号|故障|构造方法|效果|怎么看|
|---|---|---|---|---|
|1|TP和注意力头数不整除|Qwen3-8B（32头）用3卡，TP=3|启动参数校验失败：num_attention_heads (32) must be a multiple of tensor_model_parallel_size (3)|启动日志报错|
|2|卡数和并行规模不整除|4卡，TP=1、PP=3|启动参数校验失败：world size (4) is not divisible by total_model_size|启动日志报错|
|3|层数和PP不整除|num_layers=5、PP=2，使用均匀切分|启动参数校验失败：Number of layers should be divisible by the pipeline-model-parallel size；合法的num_layer_list非均匀切分不受此均分条件限制|启动日志报错|
|4|GBS和MBS×DP不整除|GBS=63、MBS=1、DP=2；分别不加和加--decrease-batch-size-if-needed|不加开关时参数校验失败；加开关时通过，实际GBS调整为62，改变训练批量。日志原文见表后|报错，或日志里的实际GBS|
|5|序列长度超过位置上限|seq_length=4096、max_position_embeddings=2048|启动参数校验失败；当前版本用RoPE也报错：max_position_embeddings (2048) must be greater than or equal to seq_length (4096)|启动日志报错|
|6|query groups和头数不匹配|32头，num_query_groups=12、TP=1|能通过参数校验；同类不整除配置在首次前向的注意力层出现shape错误（公开issue依据）。本版本只要求groups % TP == 0，TP大于groups时会被拒绝|首次前向报错位置：attention.py的mixed_qkv.view(...)|
|7|并行切分合法但改变了|4卡，TP1 PP2 DP2改为TP2 PP2 DP1|两种配置都通过参数校验；切分方式改变，训练时观察数值和速度是否偏离基线|对比loss、grad_norm、step时间|
|8|学习率异常|--lr和--min-lr同时放大10倍：1.25e-6→1.25e-5，1.25e-7→1.25e-6|可能出现loss和grad_norm偏离，严重时NaN或震荡|每步learning rate、loss、grad_norm|
|9|数据顺序改变|改--seed生成新shuffle缓存；或在独立缓存目录将shuffle_index.npy改为保持格式与有效索引的顺序排列。GPT预训练的--no-shuffle不控制这条shuffle构建路径|样本顺序改变，观察前几步loss差异|shuffle_index.npy的SHA、前若干样本ID、第一步loss|
|10|环境和checkpoint配置错误|设备不可见、MASTER端口冲突、HCCL超时过小；checkpoint路径不存在或分片与当前拓扑不一致|启动失败或运行异常，如HCCL超时、rank退出、加载失败|退出码和各rank报错|

第4条日志原文（保留原拼写）：

```text
decreasing batch size from 63 to 62to keep divisiblity by micro_batch_size=1 * data_parallel_size=2
```

依据与适用版本：MindSpeed-LLM 95cebe91、torch 2.1.0、CANN 9.3.0-rt。第1–5、7条做过参数校验级实测，不表示完成训练；第6条为参数校验实测加[Megatron-LM issue #5755](https://github.com/NVIDIA/Megatron-LM/issues/5755)的首次前向错误证据，本环境未实跑前向；第8–10条为方法，未实测，其中第9条“改seed会改变shuffle”已做函数级实测。较新的上游版本中，第5条仅对learned_absolute检查位置上限，第6条会在参数校验时直接拒绝头数与groups不整除。

## 7 性能影响

本节使用关闭logits采集时的性能测试。token/s=该阶段响应中实际completion tokens总数÷该阶段请求总耗时（包含prefill与客户端等待），不是纯decode吞吐。B8汇总八条输出，不能与单题吞吐直接比较。数值只适用于所列短题与当前组合。

下表列出有完整操作计时的代表项。inject/clean是客户端观察耗时，65项各自的故障token/s见第4章。基线、故障、恢复的实测记录索引见附录。

|公开名|inject秒|clean秒|基线token/s|故障token/s|相对基线|
|---|---|---|---|---|---|
|weight.requant_bias|2.006|0.975|3.653|2.203|60.3%|
|activation.swiglu_precision|0.308|0.309|3.677|2.017|54.9%|
|mlp.contribution_loss|0.304|0.307|3.741|2.133|57.0%|
|lm_head.vocabulary_collapse|0.636|0.653|3.687|1.935|52.5%|
|kv.key_quant.int4.token_post|0.639|0.690|3.700|1.985|53.6%|
|attention.alias_write_loss|0.300|0.298|3.696|2.141|57.9%|
|norm.output_gain|0.312|0.324|3.693|2.053|55.6%|
|projection.input_buffer_swap|0.327|0.328|3.563|1.029|28.9%|
|sampling.noise_bias|0.302|0.301|3.624|2.122|58.6%|
|kv.misdirect.in_block|0.649|0.724|3.692|不适用|非有限返回|
|kv.tail_corruption|0.308|0.301|3.435|1.983|57.7%|
|logits.inf|0.309|0.302|3.726|不适用|非有限返回|

可精确关联控制计时的56项，inject范围0.298–2.006秒，clean范围0.296–0.980秒。因此不能把全部能力都描述成“约0.3秒”。开启logits采集还会增加数据复制和取证成本，性能对比必须保持采集开关一致。

## 8 常见问题与排查

|问题|先检查什么|处理方法|
|---|---|---|
|清理PYTHONPATH后找不到acl|是否在source CANN之后再次unset|由管理员检查产品安装与CANN环境，清理开发目录路径后重新加载镜像CANN脚本；用python -c 'import acl'检查；不要用另一个CANN版本补库|
|dcat连不上或连错实例|echo "$DCAT_B3_URL"，readiness与两rank审计，容器内外端口|CLI URL、服务DCAT_B3_PORT、--port对应同一进程；新终端重新export。旧URL可能仍返回成功，不能只看HTTP 200|
|视觉注入后看不到效果|encoder cache是否重置、视觉塔是否加载|按3.2节每次图片请求前POST /reset_encoder_cache，使用组合配置；不能在文本实例上证明视觉项|
|B8请求ID不一致|实际调度记录中的后缀与choices[].index|引擎可能追加随机后缀；保存实际ID，按choice index对齐八题，并以真实合批/消费记录确认命中|
|开启logits采集后明显变慢|measurement_enabled与基线是否一致|日常展示关闭采集；数值测量另开同条件对照，不把采集成本算成纯故障成本|
|已有其他owner|dcat "query fault"及两个rank的status/audit|先找该会话操作者完成clean；不强制接管、不把别人的owner写成自己的；未知来源先保留状态与日志|
|服务重启后状态怎样看|新进程bootstrap、audit及readiness|旧会话JSON只是历史；以新两rank状态为准。重启是独立恢复方式，不能把它算成旧clean成功|
|recovery_required=true|隔离原因、各rank审计、清理回执|停止新请求与inject；按提示由原会话执行安全clean；仍无法证明恢复则重启专用实例，再bootstrap/audit。health存活不代表状态可信|
|回答不变，是否失败|query命中/消费、推荐题、短输出与采样参数|先用原示例请求包请求复现；文字不变仍可能有数值偏差。所列实测结果不提供NLL/PPL或完整logits恢复结论|
|NONFINITE_RESULT没有正常choices|是否属于目录中已归因的非有限机制|保存status/reason和query；非有限是本项效果。普通500、解析错误或超时不算通过|

## 9 附录：术语、产品版本与证据

### 9.1 术语

|术语|含义|
|---|---|
|owner|一次注入会话的归属标识，防止不同控制者相互清理|
|audit|检查各rank的活跃hook、租约、快照等资源是否清零|
|rank|并行组中的Worker编号；本文实测组合有两个rank|
|示例请求包|固定请求、图片和使用示例的配套文件|
|持久类|跟踪权重或KV区域的原字节和恢复，直到生命周期结束或clean|
|瞬时类|在算子输入、输出或包装边界作用；开启后符合条件的调用持续注入|
|结构化非有限值|识别到NaN/Inf后返回的状态，代替正常概率JSON|

### 9.2 产品版本与适用环境

产品版本：2026-12-06发布版。发行提交54c8512545b602322204b4bf88ada03124653781；源码提交cf6dc0ace9641661fad41982645acf390dadb2ca。

实测推理环境：A2 910B4、Qwen3.8-27B W8A8、TP2、eager；openEuler 20.03 LTS-SP3；驱动25.5.0.b060、固件7.8.0.5.201；CANN 9.1.0；torch 2.10.0+cpu、torch_npu 2.10.0.post4；vLLM 0.26.0、vLLM-Ascend 0.26.0rc1。图模式、PP/DP/EP、MoE和TP4实机未验证。

训练适用版本：MindSpeed-LLM 95cebe91、torch 2.1.0、CANN 9.3.0-rt。

### 9.3 下载与证据

[配套代码包与使用包下载目录](https://github.com/spike677/vllm_ascend_op_fi/tree/codex/b3-docs-20261206/releases/demoncat-pfi-rc1-20261207)。下载两个ZIP及各自的.sha256文件，校验与目录结构见使用包README。视觉图片以data URI内嵌在固定请求中，无需另配图片路径；B8八题和8K长前缀也已包含在原始请求文件中。

[产品包](https://github.com/spike677/vllm_ascend_op_fi/raw/54c8512545b602322204b4bf88ada03124653781/releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip)，SHA256：a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a。

[示例请求包](https://github.com/spike677/vllm_ascend_op_fi/raw/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip)，SHA256：56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85。

[测试报告与操作原件](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)。配置实验原件SHA256：9bcad5c702258dc85a887a58d98802dffce8ea8a41d61885cf19a384028cf488。65项效果和性能来源保存在user-guide-evidence-65.json，固定配方保存在catalogue-65.json。

本说明不承诺固定题目以外的效果强度。训练运行时注入、KL/MSE/熵和自动结果关联未实现；第28行是Attention输出衰减代理，第39行是局部累加结果代理。输出改变应结合题目判断，不能一律称为答案错误。
