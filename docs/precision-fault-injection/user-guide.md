# 精度故障注入使用说明

B.3 rc1，文档修订2，2026-12-06。

## 1 5分钟上手

服务已启动、dcat已配置时，用本节完成一次权重量化偏移。尚未安装的用户先看第2章。这里的“5分钟”表示最短操作路径，不是耗时承诺。

准备同一服务的业务地址 SERVICE_URL、已解压的组合工具目录 KIT，以及新的输出目录 OUT。下列命令在已配置dcat的终端执行；控制地址必须指向这台推理实例，检查方法见2.2节。

```bash
export SERVICE_URL="http://127.0.0.1:${SERVICE_PORT:?请先设置服务端口}"
export DCAT_B3_URL="$SERVICE_URL"
: "${KIT:?请设置已解压的KIT目录}"
NAME=weight.requant_bias
OUT="$PWD/demo-weight-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
dcat "list fault"
dcat "show $NAME"
```

预期：list中能找到weight.requant_bias；show显示“权重量化偏移”、作用位置和状态。请先确认没有其他人正在注入。[服务与列表截图](https://github.com/spike677/vllm_ascend_op_fi/blob/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206/originals/3-h6.png)。

定义一次请求函数，后续三个阶段使用完全相同的请求文件：

```bash
infer_stage() {
  local stage="$1" k
  for k in 4 8; do
    curl -sS -H 'Content-Type: application/json' \
      "$SERVICE_URL/v1/completions" \
      --data-binary @"$KIT/requests/$NAME-$k.json" \
      -o "$OUT/$stage-$k.json" -w 'HTTP=%{http_code}\n' || return
    jq '{status,reason,choices:[.choices[]? | {index,text,finish_reason}]}' \
      "$OUT/$stage-$k.json" || return
  done
}
infer_stage baseline
```

预期：返回HTTP成功、正常回答。题目为“解释天空为什么蓝”，4和8 token输出较短，finish_reason=length属于正常截断。[基线截图](https://github.com/spike677/vllm_ascend_op_fi/blob/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206/originals/3-i6.png)。保留完整JSON。

```bash
dcat "inject $NAME"
```

预期：显示注入成功和位置，退出码0。成功后再执行下一块。[注入截图](https://github.com/spike677/vllm_ascend_op_fi/blob/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206/originals/m7.png)。

```bash
infer_stage fault
dcat "query $NAME"
```

预期：固定演示题的回答相对基线发生变化，query中的请求/调用计数增加、失败数为0。已归档日常检查为2/2变化；这不表示任意问题都必然答错。[故障推理与query截图](https://github.com/spike677/vllm_ascend_op_fi/blob/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206/originals/n7.png)。

```bash
dcat "clean $NAME"
```

预期：清除成功、“已恢复，可以继续服务”、退出码0。随后执行：

```bash
infer_stage restored
curl -fsS -H 'Content-Type: application/json' \
  "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit.json"
jq . "$OUT/audit.json"
```

预期：恢复回答与基线相同；两个rank均报告清理完成，owner为空、资源归零、recovery_required=false。第3.3节给出自动比较片段。截图清单第2行P7记录了clean与恢复，完整原件见[测试报告](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)。clean失败时按第8章处理，不继续下一项。

## 2 使用范围、dcat配置与启动

### 2.1 先确认这些限制

|项目|本版本的使用范围|
|---|---|
|硬件与软件|A2 910B4、Qwen3.8 W8A8、vLLM 0.26与Ascend 0.26rc1、CANN 9.1.0；具体版本见附录|
|并行与执行|实机只验证TP2、eager；图模式、TP4实机、PP/DP/EP、MoE未验证|
|文本并发|文本实例max-num-seqs=1；组合实例为8。KV故障遇到多请求调度帧会跳过，不能据此承诺任意并发流量都命中|
|请求长度|rc1业务API仅接受非流式、max_tokens为1、4或8的请求；上下文容量由启动参数与机制共同约束|
|复现报告|同一机制先4 token、再8 token，保持题目、参数及调用顺序；稀疏选点与调用顺序有关|
|日常使用|可以换自己的题目，不要求每次先4后8；仍受上述API和容量限制|
|故障状态|同一实例一次开启一个机制；clean恢复注入状态，业务结果恢复另用相同请求检查|

### 2.2 dcat是什么、怎样接到本服务

dcat负责解析命令，CFE配置把名字和操作映射到产品CLI，再由CLI连接推理服务。先确定使用哪一种入口：

|入口|用于什么场景|如何配置|
|---|---|---|
|黄区dcat ELF|黄区正式集成，使用其已补丁版本|在专用dcat目录旁放cfe.cnf，CFE调用的dcatpfi-registry必须路由到本版B.3 registry；黄区负责ELF集成验证|
|蓝区Python模拟器|蓝区截图、文档复现|下方函数显式指定CFE和dcatpfi-b3-registry；命令形式与ELF相同，不能把模拟器验证写成ELF已验收|

以下在装有产品wheel的环境中执行。DCAT_DIR是本次专用目录，MERGE_CFE是冻结源码tools/merge_cfe.py的路径。首次接入时把现有ELF和cfe.cnf复制到专用目录；不要直接覆盖正在使用的配置。没有旧配置的模拟器场景可创建空cfe.cnf。先指定路径，再执行：

```bash
: "${DCAT_DIR:?请设置专用dcat目录}"
: "${MERGE_CFE:?请设置merge_cfe.py路径}"
STAMP=$(date +%Y%m%d-%H%M%S)
cp -p "$DCAT_DIR/cfe.cnf" "$DCAT_DIR/cfe.cnf.$STAMP.bak"
sha256sum "$DCAT_DIR/cfe.cnf.$STAMP.bak"
dcatpfi-b3-registry export-cfe --output "$DCAT_DIR/b3-$STAMP.cfe"
python "$MERGE_CFE" --existing "$DCAT_DIR/cfe.cnf" \
  --addition "$DCAT_DIR/b3-$STAMP.cfe" --check
```

只有check成功后才追加。已有的重复旧section只警告、原字节保留；新条目与任何旧名字冲突、新条目自身重复仍拒绝。不要重复追加本版65项。

```bash
python "$MERGE_CFE" --existing "$DCAT_DIR/cfe.cnf" \
  --addition "$DCAT_DIR/b3-$STAMP.cfe" --output "$DCAT_DIR/cfe-$STAMP.merged"
cp "$DCAT_DIR/cfe-$STAMP.merged" "$DCAT_DIR/cfe.cnf"
sha256sum "$DCAT_DIR/cfe.cnf"
```

模拟器的dcat函数如下。黄区ELF不使用这个函数，而使用其同目录cfe.cnf及已配置的registry包装入口。

```bash
export DCAT_B3_URL="http://127.0.0.1:${SERVICE_PORT:?请设置实际端口}"
dcat() {
  python -m dcatpfi_tools.dcat_compat "$@" \
    --cfe "$DCAT_DIR/cfe.cnf" --registry-cli dcatpfi-b3-registry
}
curl -fsS "$DCAT_B3_URL/b3/readiness"
curl -fsS -H 'Content-Type: application/json' \
  "$DCAT_B3_URL/b3/control" -d '{"action":"audit"}'
dcat "list fault"
```

控制URL只接受本机IPv4回环地址。SERVICE_URL是业务API地址，DCAT_B3_URL是运行CLI的环境所见的控制地址。容器内执行CLI时使用容器内端口，宿主机访问时使用映射端口，不能混用；不要沿用旧终端里另一实例的URL。服务进程的DCAT_B3_PORT必须等于其--port。先检查readiness及两个rank审计，再开始inject。

黄区CFE模板中的可执行名固定为dcatpfi-registry；本版实现入口是dcatpfi-b3-registry。由集成者在专用PATH中配置前者转调后者，保留原有B.2目录与包装入口。例如专用bin目录中的脚本内容如下，赋可执行权限后仅在该会话前置PATH；不要覆盖全局旧入口：

```bash
#!/usr/bin/env bash
exec dcatpfi-b3-registry "$@"
```

此包装只服务本版公开名，旧B.2名字不作为别名接受。恢复CFE时复制本次备份回来，并恢复原PATH。生成/追加CFE只增加命令入口，不授予验收资格。

### 2.3 安装与启动环境

模型只读挂载。产品和KIT的下载与SHA在附录。按candidate/dependencies.json准备匹配的依赖wheel，所有产品导入来自安装目录。下列路径变量由部署者指定，没有默认路径：MODEL_DIR（模型）、DEPENDENCY_WHEELS（依赖）、CANDIDATE_DIR（产品wheel）、NATIVE_DIR（Native库）、CANN_ENV（镜像CANN环境脚本）、EVIDENCE_DIR（本次输出）。SERVICE_PORT须选空闲端口，LOOPBACK_HOST设为127.0.0.1。

```bash
unset PYTHONPATH
source "$CANN_ENV"
python -m pip install --no-index --no-deps --no-compile "$DEPENDENCY_WHEELS"/*.whl
python -m pip install --no-index --no-deps --no-compile "$CANDIDATE_DIR"/*.whl
python -c 'import acl; import vllm_ascend.worker.worker'
export PYTHONDONTWRITEBYTECODE=1 DCAT_B3_KV_ENGINE=1
export DCAT_B3_MODE=daily DCAT_B3_AUTHORITY=dedicated-candidate
export LOOPBACK_HOST=127.0.0.1
export SERVICE_URL="http://$LOOPBACK_HOST:$SERVICE_PORT"
export DCAT_B3_PORT="$SERVICE_PORT" DCAT_B3_URL="$SERVICE_URL"
export DCAT_B3_NATIVE_LIBRARY="$NATIVE_DIR/libdcat_postwrite.so"
export DCAT_B3_NATIVE_SHA256=d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP="$LOOPBACK_HOST" GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
export OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

VLLM_SERVER_DEV_MODE和VLLM_ALLOW_INSECURE_SERIALIZATION只能在专用测试实例开启，不要在生产业务实例开启。控制口保持本机访问，使用可信安装包。

|变量|作用与是否必需|本手册取值与未设置行为|
|---|---|---|
|DCAT_B3_AUTHORITY|本版专用实例准入，必需|dedicated-candidate；未设置拒绝|
|DCAT_B3_MODE|日常/验收模式选择|daily，也是产品默认；本手册不启用acceptance|
|DCAT_B3_KV_ENGINE|启用Engine侧KV读取/归还边界，KV项必需|1；未设置不安装该边界|
|DCAT_B3_PORT、DCAT_B3_URL|服务调度控制端口、CLI控制URL，必须显式对齐|分别取实际--port及回环URL；不沿用代码历史默认端口|
|DCAT_B3_NATIVE_LIBRARY、DCAT_B3_NATIVE_SHA256|Native投影/Attention/KV项的可信库和字节身份|匹配附录postwrite库；这些项必需，其他项无需因此加载该库|
|DCAT_B3_HCCL_LIBRARY、DCAT_B3_HCCL_SHA256、LD_PRELOAD|原生HCCL拦截库|仅comm.allreduce_quant.native需要；其他故障不需要LD_PRELOAD|
|VLLM_WORKER_MULTIPROC_METHOD|Worker启动方式，复现参数|spawn；不设时沿用镜像默认|
|VLLM_SERVER_DEV_MODE、VLLM_ALLOW_INSECURE_SERIALIZATION|本测试控制链所需的开发RPC与序列化|1；专用测试实例必需，不用于生产；不设时按镜像默认|
|VLLM_HOST_IP、GLOO_SOCKET_IFNAME|本机进程组会合地址和接口|127.0.0.1、lo；本机复现参数，不是跨机模板|
|HCCL_CONNECT_TIMEOUT、HCCL_EXEC_TIMEOUT|通信连接和执行超时|120、120；复现参数，不设时按镜像默认|
|OMP_NUM_THREADS、TASK_QUEUE_ENABLE|CPU线程数、NPU任务队列设置|4、0；复现参数，不设时按镜像默认|
|HF_HUB_OFFLINE、TRANSFORMERS_OFFLINE|禁止在线下载模型依赖|1；离线复现建议，不设时按依赖默认|
|TOKENIZERS_PARALLELISM|tokenizer线程策略|false；复现参数，不设时按依赖默认|
|PYTHONDONTWRITEBYTECODE|不生成pyc|1；可选，不影响故障参数|
|PYTHONPATH|清除开发目录污染后，由CANN脚本补回acl导入路径|不能在source CANN后再清空；没有统一固定值|
|ASCEND_RT_VISIBLE_DEVICES|设备可见性|已验证容器内未设置；卡位由容器设备映射决定|

### 2.4 文本服务与组合服务

文本服务命令：

```bash
python -m dcatpfi_tools.b3_serve \
 --model "$MODEL_DIR" --served-model-name acceptance \
 --host "$LOOPBACK_HOST" --port "$SERVICE_PORT" \
 --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 \
 --distributed-executor-backend mp --enforce-eager \
 --no-enable-prefix-caching --no-async-scheduling --enable-chunked-prefill \
 --max-num-batched-tokens 8192 --max-model-len 8192 --max-num-seqs 1 \
 --block-size 128 --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code \
 --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.b3_extension.B3Extension \
 --limit-mm-per-prompt '{"image":0,"video":0}'
```

served-model-name设为acceptance是因为KIT固定请求里的model字段使用这个名字；换名字时必须同步修改自己的请求，不能再声称使用原KIT字节。组合服务沿用此命令，将max-num-seqs改为8、limit-mm-per-prompt改为'{"image":1,"video":0}'，并加--mm-processor-cache-gb 0。依次执行视觉、B8、8K和通信，各故障之间clean。

仅运行原生HCCL变体时，在启动服务之前加：

```bash
export DCAT_B3_HCCL_LIBRARY="$NATIVE_DIR/libb3_hccl_quant.so"
export DCAT_B3_HCCL_SHA256=379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17
export LD_PRELOAD="$DCAT_B3_HCCL_LIBRARY"
```

服务就绪后执行bootstrap，再audit，两个rank响应且资源归零后方可使用：

```bash
curl -fsS "$SERVICE_URL/health"
curl -fsS -H 'Content-Type: application/json' \
 "$SERVICE_URL/b3/control" -d '{"action":"bootstrap"}'
curl -fsS -H 'Content-Type: application/json' \
 "$SERVICE_URL/b3/control" -d '{"action":"audit"}'
```

已有vLLM服务如何接入：不能在正在运行的进程上只补一条worker-extension参数。普通vllm serve加B3Extension的接法未验证，也缺少b3_serve安装的业务API与Engine KV屏障。请另起上述专用测试实例；替换launcher需要一并证明控制API、KV屏障、隔离和恢复路径，不能视为等价启动。CANN如需overlay，只读挂回同镜像原字节及原路径；不要替换为其他版本库。

## 3 使用自己的请求与恢复检查

### 3.1 用自己的题目

先保存一份请求JSON，再用同一文件跑baseline、fault和restored。不要每个阶段重写prompt。日常请求可以直接选择8 token；只有复现报告时才必须按4→8顺序。以下以已经启动的文本服务为例：

```bash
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

视觉：用KIT图片请求，调用 /v1/chat/completions，显示choices[].message.content。每次curl之前调用POST /reset_encoder_cache；三个阶段的4/8共六次请求都要重置，不能只在首次重置。若重置失败停止该项。

```bash
curl -fsS -X POST "$SERVICE_URL/reset_encoder_cache"
curl -sS -H 'Content-Type: application/json' "$SERVICE_URL/v1/chat/completions" \
  --data-binary @"$REQUEST4" -o "$OUT/$STAGE-4.json" -w 'HTTP=%{http_code}\n'
jq '{status,reason,choices:[.choices[]? | {index,text:.message.content,finish_reason}]}' "$OUT/$STAGE-4.json"
```

随后再重置并发送REQUEST8。B8：每阶段发两次八题批量请求，第一次max_tokens=4，完成后第二次max_tokens=8；不得改为八条串行单题，核对实际合批与query消费。按choice index对齐八题。8K：使用包内跨4096位置的长prompt，保持8192容量。通信：使用组合实例和匹配HCCL库，检查两个rank都命中真实通信；不能以单rank模拟替代。

### 3.3 恢复核对与审计

clean后按choice index比较baseline/restored的text（视觉为message.content）、finish_reason以及接口实际提供的token_ids。4与8两档分别比较，B8每档八题逐条比较。视觉未返回token_ids时不宣称token-ID逐位一致。可将以下脚本保存为核对片段，正常应得到两个True：

```bash
python - "$OUT" <<'PY'
import json,pathlib,sys
p=pathlib.Path(sys.argv[1])
def choices(stage,k):
    d=json.loads((p/f'{stage}-{k}.json').read_text())
    assert d.get('status')!='NONFINITE_RESULT'
    return sorted([(c['index'],c.get('text',c.get('message',{}).get('content')),
                    c.get('token_ids'),c.get('finish_reason')) for c in d['choices']])
for k in (4,8):
    ok=choices('baseline',k)==choices('restored',k)
    print(k,'token恢复一致=',ok)
    assert ok
PY
curl -fsS -H 'Content-Type: application/json' "$SERVICE_URL/b3/control" -d '{"action":"audit"}' > "$OUT/audit.json"
```

audit须两rank都有结果，owner为空、active_hooks/kv_leases/method_pins/snapshots/native_regions/hccl_state/hccl_buffer_bytes/pending归零，recovery_required=false。常驻dispatcher安装不算活跃故障残留。用clean回执顶层audit判断清理后状态，不能误用清理前快照。此响应比较不等于完整logits逐位恢复；后者需独立测量原件，本轮截图没有执行。

### 3.4 返回码与异常处理

|返回|含义|处理|
|---|---|---|
|0|控制操作完成|继续下一阶段；clean后仍核对恢复响应与审计|
|4|契约拒绝|查看拒绝码；所有rank未改动且service_healthy时可继续；不要接管其他owner|
|5|内部错误或恢复未证实|保留JSON、服务日志、rank审计；查看recovery_required和暂停原因|
|recovery_required=true|状态不再可信，服务隔离|停止业务流量，不重复inject；按产品提示进行安全clean，无法完成则重启专用实例；重启另记，不能记为clean通过|

超时或卡死不自动重放算子、不改原件，不凭health存活推断权重或KV已恢复。仅停止本任务实例；设备释放和隔离撤销由窗口控制者执行。配置启动进程exit1与上述dcat返回码不同。


## 4 按现象选择故障

### 4.1 先选现象

|想观察的现象|可选公开名|如何判断|
|---|---|---|
|NaN/Inf或结构化非有限结果|activation.nan/inf、logits.nan/inf、kv.nan、projection.nonfinite；kv.misdirect.in_block/cross_block也实测为非有限|看NONFINITE_RESULT与query消费；不是看正常答案是否改变，普通HTTP错误不算|
|乱码或严重文本扰动|weight.zero/random、activation.random、logits.random|这些项有回答变化证据；是否乱码须看保存的文字，本次没有统一“乱码率”，不能把回答变化率叫乱码率|
|答案偏离|weight.requant_bias、mlp.contribution_loss、norm.output_gain、quant.saturation|用同一道题比较；截断答案不同不自动等于答错|
|轻微数值偏差|activation.precision、vision.compute_precision、kv.key_quant.*|精度类可用于此目的，但rc1固定配方并非轻微效果保证；短文本不变时另做数值测量。本轮截图未测NLL/PPL|

### 4.2 65项汇总

“日常”分母按KIT的4/8请求实际choice数量计算：普通项2条，B8为16条。另列能定位原件的16条完整检查；完整检查可能来自先前源码身份和已批准迁移，来源与SHA逐项保存在user-guide-evidence-65.json，不与日常数据混为一个样本。没有汇入的完整检查不补猜数字。回答变化率只描述这些题目。

每项推荐题的精确文本是KIT/requests/公开名-4.json和公开名-8.json；长前缀、图片与B8不要按表中简称重写。故障token/s来自关闭logits采集的日常检查；非有限返回没有有效token usage，故列“不适用”，不是0 token/s。text表示文本配置，其余四类使用组合配置。

kv.key_quant.int4.*对应的B.2旧名包含int8_*。旧名描述存储类型，当前实际有效量化整数范围是[-7,7]，因此公开名按有效精度称int4；并非换成了另一个机制。pre变体使用旋转前尺度，允许旋转后饱和。

|公开名与中文名|对象与生效方式|配置|实测效果（日常/完整）|推荐演示题|故障token/s|库行与B.2旧名|
|---|---|---|---|---|---|---|
|weight.requant_bias<br>权重量化偏移|全注意力输出投影<br>持久权重|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.203|2<br>external.row2_faulty_requant|
|weight.sign_corruption<br>权重符号翻转|全注意力输出投影<br>持久权重|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.184|2<br>external.row2_param_perturb|
|activation.swiglu_precision<br>激活精度降低|SwiGLU 输出<br>瞬时|text|回答变化 1/2<br>完整：变化 6/16|解释天空为什么蓝|2.017|3<br>3.act_fn_output_mantissa3_round|
|rope.position_clip<br>位置索引截断|旋转位置编码调用点<br>瞬时|8k|回答变化 2/2<br>完整：变化 2/16|长前缀＋整数排序91、17、63、4、28|1.809|6<br>external.row6_rope_clip4096|
|projection.input_attenuation<br>投影输入衰减|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.937|7<br>external.module_input_gain|
|mlp.contribution_loss<br>MLP 贡献丢失|MLP 输出<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.133|7<br>external.mlp_output_rows|
|quant.saturation<br>量化饱和|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.662|9<br>external.quant_result_saturation|
|quant.batch_scale_crowding<br>批内尺度挤压|动态量化投影<br>瞬时|b8|回答变化 16/16<br>完整：变化 16/16|八题批量（含离群长题）|10.462|10<br>quant.batch_shared_scale|
|quant.scale_overestimate<br>量化尺度偏大|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.851|10<br>10.qmm_pertoken_scale_gain|
|quant.activation_requant<br>激活重量化|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.701|11<br>11.faulty_requant_half|
|lm_head.vocabulary_collapse<br>词表权重坍塌|词表投影<br>持久权重|text|回答变化 2/2<br>完整：变化 3/16|整数排序91、17、63、4、28|1.935|12<br>external.row12_lm_head_weight|
|kv.key_quant.int4.token_post<br>Key 整数量化 int4.token_post|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 9/16|解释天空为什么蓝|1.985|14<br>external.row14_int8_token_post|
|kv.key_quant.int4.head_post<br>Key 整数量化 int4.head_post|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 8/16|解释天空为什么蓝|2.007|14<br>external.row14_int8_head_post|
|kv.key_quant.fp8_coarse.token_post<br>Key 浮点量化 fp8_coarse.token_post|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 8/16|解释天空为什么蓝|1.949|14<br>external.row14_fp8_token_post|
|kv.key_quant.fp8_coarse.head_post<br>Key 浮点量化 fp8_coarse.head_post|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 12/16|解释天空为什么蓝|1.972|14<br>external.row14_fp8_head_post|
|kv.key_quant.int4.token_pre<br>Key 整数量化 int4.token_pre|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 6/16|解释天空为什么蓝|1.938|14<br>external.row14_int8_token_pre_saturating|
|kv.key_quant.int4.head_pre<br>Key 整数量化 int4.head_pre|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 10/16|解释天空为什么蓝|1.954|14<br>external.row14_int8_head_pre_saturating|
|kv.key_quant.fp8_coarse.token_pre<br>Key 浮点量化 fp8_coarse.token_pre|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 10/16|解释天空为什么蓝|1.930|14<br>external.row14_fp8_token_pre_saturating|
|kv.key_quant.fp8_coarse.head_pre<br>Key 浮点量化 fp8_coarse.head_pre|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 11/16|解释天空为什么蓝|1.917|14<br>external.row14_fp8_head_pre_saturating|
|attention.alias_write_loss<br>别名写入丢失|全注意力后端<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.141|15<br>15.alias_detach|
|vision.compute_precision<br>视觉计算精度降低|视觉 Conv3d<br>瞬时|vision|回答变化 2/2<br>完整：变化 14/16|包内图片＋原提问|2.030|16、20、32<br>20.operator_input_precision_transform.to_fp16；external.conv3d_compute_downcast；external.conv3d_internal_recompute|
|vision.spatial_padding<br>视觉填充偏移|视觉 Conv3d<br>瞬时|vision|回答变化 2/2<br>完整：变化 16/16|包内图片＋原提问|1.609|17<br>17.spatial_padding|
|vision.output_gain<br>输出放大|视觉 Conv3d<br>瞬时|vision|回答变化 2/2<br>完整：变化 14/16|包内图片＋原提问|1.995|17<br>external.conv3d_output_gain|
|norm.output_gain<br>输出放大|注意力前后归一化<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.053|18<br>18.api_half|
|lm_head.accumulation_precision<br>累加精度降低|词表投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.941|19<br>external.row19_bf16_reverse_splitk|
|projection.input_buffer_swap<br>输入缓冲区替换|残差输入投影<br>瞬时|text|回答变化 2/2<br>完整：变化 14/16；非有限 2/16|解释天空为什么蓝|1.029|20<br>20.buffer_substitute|
|vision.operand_quant<br>视觉操作数量化|视觉 Conv3d<br>瞬时|vision|回答变化 2/2<br>完整：变化 12/16|包内图片＋原提问|2.027|20<br>20.operator_input_precision_transform；20.operator_input_precision_transform.bits2；20.operator_input_precision_transform.bits4|
|weight.scale_corruption<br>权重尺度损坏|全注意力输出投影<br>持久权重|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.174|21<br>external.row21_param_perturb|
|rope.position_row_swap<br>位置行错位|旋转位置编码调用点<br>瞬时|text|回答变化 2/2<br>完整：变化 2/16|复述口令ZEBRA-7319|2.091|22<br>22.wrong_row|
|projection.nonfinite<br>投影非有限值|末层 MLP 输出投影<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|23<br>39.output_proxy|
|sampling.noise_bias<br>采样噪声偏置|采样器<br>瞬时|text|回答变化 2/2<br>完整：变化 10/16|解释天空为什么蓝|2.122|24<br>external.row24_exponential_noise|
|attention.destination_misdirect<br>注意力目标缓冲区错误|全注意力后端<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.911|26<br>26.fia_destination|
|attention.denominator_proxy<br>注意力输出衰减|全注意力后端<br>瞬时|text|回答变化 2/2<br>完整：变化 10/16|解释天空为什么蓝|2.120|28<br>28.fia.query_partition_proxy|
|norm.variance_over<br>归一化方差偏大|注意力前后归一化<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.055|30<br>18.variance_over4|
|norm.variance_under<br>归一化方差偏小|注意力前后归一化<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.995|30<br>18.variance_under4|
|quant.scale_transfer_corruption<br>量化尺度传递错误|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.844|31<br>31.scale_transfer_break|
|quant.requant_path<br>重量化路径错误|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.700|31<br>31.dequant_requant_path|
|vision.input_quant<br>视觉输入量化|视觉 Conv3d<br>瞬时|vision|回答变化 2/2<br>完整：变化 10/16|包内图片＋原提问|2.032|32<br>32.conv3d_input_e4m3range_fakequant|
|quant.rounding_bias<br>舍入偏置|动态量化投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.703|37<br>external.row37_rounding_trunc|
|comm.allreduce_quant.entry<br>通信精度降低（通信入口）|TP 通信缓冲区<br>瞬时|communication|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.059|38<br>external.row38_entry_int8|
|comm.allreduce_quant.native<br>通信精度降低（原生HCCL）|TP 通信缓冲区<br>瞬时|communication|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.120|38<br>external.row38_hccl_int8|
|matmul.accumulation_range<br>累加范围受限|本地列切分投影<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.573|39<br>39.matmul_range|
|kv.misdirect.in_block<br>KV 写入错位|全注意力缓存<br>持久KV|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|40<br>external.row40_in_block|
|kv.misdirect.cross_block<br>KV 写入错位|全注意力缓存<br>持久KV|text|结构化非有限 2/2<br>完整：非有限 16/16|长前缀＋解释天空为什么蓝|不适用（非有限）|40<br>external.row40_cross_block|
|kv.tail_corruption<br>KV 尾部损坏|全注意力缓存<br>瞬时|text|回答变化 2/2<br>完整：变化 2/16|解释天空为什么蓝|1.983|41<br>41.tail_column|
|weight.bitflip_sign<br>权重符号位翻转|全注意力输出投影<br>持久权重|text|回答变化 1/2<br>完整：变化 6/16|解释天空为什么蓝|2.176|通用<br>无|
|weight.zero<br>权重置零|全注意力输出投影<br>持久权重|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.192|通用<br>无|
|weight.random<br>权重随机值|全注意力输出投影<br>持久权重|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.183|通用<br>无|
|weight.precision<br>权重精度降低|全注意力输出投影<br>持久权重|text|回答变化 1/2<br>完整：变化 6/16|解释天空为什么蓝|2.197|通用<br>无|
|activation.bitflip_sign<br>激活符号位翻转|归一化与 SwiGLU 激活<br>瞬时|text|回答变化 1/2<br>完整：变化 6/16|解释天空为什么蓝|1.630|通用<br>无|
|activation.bitflip_exponent<br>激活指数位翻转|归一化与 SwiGLU 激活<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|activation.zero<br>激活置零|归一化与 SwiGLU 激活<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.787|通用<br>无|
|activation.nan<br>激活NaN|归一化与 SwiGLU 激活<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|activation.inf<br>激活正无穷|归一化与 SwiGLU 激活<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|activation.random<br>激活随机值|归一化与 SwiGLU 激活<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.558|通用<br>无|
|activation.precision<br>激活精度降低|归一化与 SwiGLU 激活<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.528|通用<br>无|
|kv.bitflip_sign<br>Key符号位翻转|全注意力缓存<br>持久KV|text|回答变化 2/2<br>完整：变化 2/16|解释天空为什么蓝|1.899|通用<br>无|
|kv.bitflip_exponent<br>Key指数位翻转|全注意力缓存<br>持久KV|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|kv.zero<br>Key置零|全注意力缓存<br>持久KV|text|回答变化 1/2<br>完整：变化 14/16|解释天空为什么蓝|1.966|通用<br>无|
|kv.nan<br>KeyNaN|全注意力缓存<br>持久KV|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|kv.random<br>Key随机值|全注意力缓存<br>持久KV|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|1.941|通用<br>无|
|kv.precision<br>Key精度降低|全注意力缓存<br>持久KV|text|回答变化 2/2<br>完整：变化 7/16|法语翻译（quick brown fox句）|1.903|通用<br>无|
|logits.nan<br>logitsNaN|logits<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|logits.inf<br>logits正无穷|logits<br>瞬时|text|结构化非有限 2/2<br>完整：非有限 16/16|解释天空为什么蓝|不适用（非有限）|通用<br>无|
|logits.random<br>logits随机值|logits<br>瞬时|text|回答变化 2/2<br>完整：变化 16/16|解释天空为什么蓝|2.173|通用<br>无|

## 5 推理配置故障

配置故障不属于65个运行时公开名。实验用原模型只读副本或启动覆盖参数，恢复靠原配置重启。第1、8行证据见测试报告第5章，归档SHA256为9bcad5c702258dc85a887a58d98802dffce8ea8a41d61885cf19a384028cf488。

|库行|构造方法|实际结果或预期|分类与恢复|
|---|---|---|---|
|1|--hf-overrides覆盖text_config.rope_parameters：YaRN factor=4、original_max_position_embeddings=4096，保留M-RoPE字段|实测16条请求中4条回答变化|效果偏离；撤销覆盖、原配置重启，16条choices恢复|
|8 PCP|--prefill-context-parallel-size 2|实测启动exit1；PCP is not supported by vLLM Ascend，要求PCP=1|启动失败；改回1并重启|
|8 DCP|--decode-context-parallel-size 2，TP2、KV heads=4|实测启动exit1；TP2必须大于总KV heads4的约束不满足|启动失败；DCP改回1，原配置重启后16条恢复|
|4|在独立校准工作区换用分布失配校准集，重新生成量化制品，保留原制品|未实测；预期量化误差和模型评测偏离，需同数据集配对比较|仅方法；恢复原量化制品并重启，不能在线clean|
|36|依据厂商支持的BIOS配置规范，在专用测试机配置副本中选择与基线不同的可恢复设置|未实测；先确定具体参数与预期指标，不能把任意BIOS变化当作精度故障|仅方法；恢复基线设置并按规范重启、校验|
|5|库行描述GPT-NeoX的RoPE能力缺失，是功能缺失而非可注入的数值故障|Qwen3.8不属于该模型与缺失路径|本组合不适用，不构造无目标写入|
|29|依赖310P硬件语义；本组合是A2 910B4|rc1不复现310P硬件本身；命名机理代理未纳入rc1|不适用；未来代理需独立命名与证据|

第8行启动拒绝不证明V4公共8恢复索引故障已实现；第13行MoE路由属于V4路线，rc1 Qwen不包含该路径。


### 5.1 第1、8行可复制命令

在单独的配置实验实例操作，先停止本任务原服务并保留日志，确认端口已释放。MODEL_DIR始终只读；SERVICE_PORT等变量沿用第2章。以下复现配置实验的普通推理服务，不安装B.3注入扩展、不与在线故障叠加。每次在前台执行一条启动命令，结束时Ctrl+C并等进程退出，再启动下一条。

```bash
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

本节仅提供构造方法、预期效果与检测方法，不含服务器审计和历史训练记录。未运行新的训练实验，也未实现训练运行时注入。使用官方训练脚本副本、独立数据缓存与输出目录，一次只改变一个逻辑配置。正式执行前先证明基线训练可运行。

源码核对快照：Megatron-LM 7f4f86c2d878cd7abb72f9de4350a07b039af803，MindSpeed-LLM c7037b26d99fdbdf6e686d92e6aa24eb1664d65e。本次只读访问未取得实际安装的训练源码，全部规则标为“待按实际绑定版本复核”。官方Qwen3脚本SHA与材料相同，但这不能证明本地绑定版本相同。逐文件SHA在upstream-source-index.json。

### 6.1 数据顺序：seed与shuffle

GPTDataset缓存身份由dataset_path、样本数、split身份及random_seed、sequence_length、split、split_matrix、tokenizer等生成MD5；文件名包含该摘要。改变seed会换缓存身份，正常流程生成/查找新的shuffle缓存，不是继续复用原seed的缓存；若新seed缓存已存在会复用它。改变seed不等于关闭shuffle。依据：[megatron/core/datasets/megatron_dataset.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/datasets/megatron_dataset.py)、[megatron/core/datasets/gpt_dataset.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/datasets/gpt_dataset.py)。

关闭样本shuffle的实验：在独立 --data-cache-path 生成与本次配置相符的缓存，备份原shuffle_index.npy，在测试副本中按相同dtype和长度写入恒等索引，再启动读取该缓存；记录原/新SHA和前若干sample ID。只替换最终shuffle index并不取消document index中的文档级随机化，结论应写“样本索引层关闭shuffle”。预期数据顺序及loss轨迹偏离；未观察到变化不能直接判故障通过。依据：[mindspeed_llm/core/datasets/gpt_dataset.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/core/datasets/gpt_dataset.py)。

--no-shuffle由指令微调的DecoderPackedMTFDataset消费，普通预训练GPTDataset没有这条开关路径。还要检查full_shuffle_instruction_dataset，避免后续再次打乱。不能只把该开关加在预训练命令上就声称关闭shuffle。依据：[mindspeed_llm/tasks/preprocess/decoder_packed_mtf_dataset.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/tasks/preprocess/decoder_packed_mtf_dataset.py)。

### 6.2 并行、结构与batch

|配置|构造方法|预期分类与检测|
|---|---|---|
|world_size/TP/PP/CP|在脚本副本构造不整除组合；常规拓扑DP=world_size÷(TP×PP×CP)，DP由框架推导，不直接赋值|启动失败；核对实际参数、组成员和拒绝栈。合法重分片本身不是故障|
|attention heads|令num_attention_heads不是TP的倍数|启动失败；查TransformerConfig参数校验|
|query groups|构造既不是TP倍数也不是TP约数的值|启动失败；合法倍数/约数不能当负例；还须满足heads可被groups整除及模型实现约束|
|层数/PP|在均匀切分路径令层数不能整除PP|启动失败；显式非均匀layout/首尾stage分配有独立规则，不能套用一条整除式|
|GBS/MBS/DP|令GBS不能被MBS×DP整除，关闭decrease-batch-size-if-needed|启动失败；该开关开启会自动下调实际GBS，可能记录日志而不中止，须核对running GBS|
|序列与位置|故障候选将max_position_embeddings设小于seq_length|结果依版本和位置编码类型；见下方限定；记录实际启动判断及长序列行为|

并行和均匀切分依据：[megatron/training/arguments.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/training/arguments.py)；heads/groups依据：[megatron/core/transformer/transformer_config.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/transformer/transformer_config.py)；batch依据：[megatron/core/num_microbatches_calculator.py](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/core/num_microbatches_calculator.py)；MindSpeed非均匀分配扩展依据：[mindspeed_llm/training/arguments.py](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/training/arguments.py)。

本次上游核对发现一处版本差异：当前Megatron的max_position_embeddings≥seq_length硬检查限定learned_absolute且未启用旧RoPE开关；RoPE/YaRN较小值可能只警告。基线仍建议令前者不小于后者，但不能写成所有版本、所有RoPE配置都必然启动失败。实际绑定版本未取得，故该实验分类须现场复核。query groups“倍数或约数”也只是其中一个约束，不能省略heads/groups整除检查。

### 6.3 优化、环境与checkpoint

|配置|构造方法|预期效果|检测方法|
|---|---|---|---|
|学习率|同时把峰值lr和min-lr按同一倍率改变，例如两者均×10，其他曲线参数不变|效果偏离；严重时NaN/Inf或loss震荡|逐step记录实际lr、loss、grad_norm、loss_scale和非有限次数；与同seed基线比较|
|优化器|在副本中单独改变weight_decay、clip_grad或Adam beta|效果偏离或运行异常，不保证立即失败|核对最终参数和梯度/权重统计，重复基线及配对训练曲线|
|长序列/batch|提高序列或MBS而保持其他项固定|可能OOM、吞吐下降或梯度轨迹变化|退出码、OOM堆栈、峰值显存、实际GBS；不能只以慢判失败|
|环境/路径|在专用测试环境使用无效设备映射、不可达会合地址、冲突端口或不存在的tokenizer/checkpoint副本路径|启动失败或运行异常|保存启动参数、各rank退出原因和完整堆栈，不修改正在工作的服务|
|checkpoint|在副本构造缺失分片、拓扑不匹配或省略optimizer/RNG恢复|启动失败，或恢复后效果偏离|核对checkpoint身份、分片、step、lr、优化器和RNG状态；不改原checkpoint|

学习率应同时调整上下限，是保持曲线比例便于归因的实验选择，不是框架强制。官方脚本同时配置lr/min-lr与decay，依据：[examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/examples/mcore/qwen3/pretrain_qwen3_8b_4K_ptd.sh)。其他配置项的定义与校验依据：[Megatron参数定义](https://github.com/NVIDIA/Megatron-LM/blob/7f4f86c2d878cd7abb72f9de4350a07b039af803/megatron/training/arguments.py)与[MindSpeed参数扩展](https://github.com/Ascend/MindSpeed-LLM/blob/c7037b26d99fdbdf6e686d92e6aa24eb1664d65e/mindspeed_llm/training/arguments.py)。

### 6.4 记录与恢复

每次保留原/改脚本、参数diff、Git与镜像身份、缓存SHA、实际并行拓扑、样本ID、loss/grad_norm/lr、退出码和恢复基线结果。分类只用“启动失败、运行异常、效果偏离”；效果偏离常为exit0。当前只给方法，没有训练故障实测通过项。恢复时使用原脚本、原缓存和原checkpoint重新运行，输出进入新实验目录。


## 7 性能影响

本节使用关闭logits采集的日常检查。token/s=该阶段响应中实际completion tokens总数÷该阶段请求总耗时（包含prefill与客户端等待），不是纯decode吞吐。B8汇总八条输出，不能与单题吞吐直接比较。数值只适用于所列短题与当前组合。

下面只列能通过review SHA精确关联到操作计时的代表项。inject/clean是客户端观察耗时；没有对应操作计时的不从截图内部计时补填。65项各自的故障token/s在第4章，全量基线、故障、恢复及原件SHA在user-guide-evidence-65.json。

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
|清理PYTHONPATH后找不到acl|是否在source CANN之后再次unset|按2.3节先清工作树路径，再source镜像CANN脚本；用python -c 'import acl'检查；不要用另一个CANN版本补库|
|dcat连不上或连错实例|echo "$DCAT_B3_URL"，readiness与两rank审计，容器内外端口|CLI URL、服务DCAT_B3_PORT、--port对应同一进程；新终端重新export。旧URL可能仍返回成功，不能只看HTTP 200|
|视觉注入后看不到效果|encoder cache是否重置、视觉塔是否加载|按3.2节每次图片请求前POST /reset_encoder_cache，使用组合配置；不能在文本实例上证明视觉项|
|B8请求ID不一致|实际调度记录中的后缀与choices[].index|引擎可能追加随机后缀；保存实际ID，按choice index对齐八题，并以真实合批/消费记录确认命中|
|开启logits采集后明显变慢|measurement_enabled与基线是否一致|日常展示关闭采集；数值测量另开同条件对照，不把采集成本算成纯故障成本|
|已有其他owner|dcat "query fault"及两个rank的status/audit|先找该会话操作者完成clean；不强制接管、不把别人的owner写成自己的；未知来源先保留状态与日志|
|服务重启后状态怎样看|新进程bootstrap、audit及readiness|旧会话JSON只是历史；以新两rank状态为准。重启是独立恢复方式，不能把它算成旧clean成功|
|recovery_required=true|隔离原因、各rank审计、清理回执|停止新请求与inject；按提示由原会话执行安全clean；仍无法证明恢复则重启专用实例，再bootstrap/audit。health存活不代表状态可信|
|回答不变，是否失败|query命中/消费、推荐题、短输出与采样参数|先用原KIT请求复现；文字不变仍可能有数值偏差。本轮日常结果不提供NLL/PPL或完整logits恢复结论|
|NONFINITE_RESULT没有正常choices|是否属于目录中已归因的非有限机制|保存status/reason和query；非有限是本项效果。普通500、解析错误或超时不算通过|

## 9 附录：术语、版本与证据

### 9.1 术语

|术语|含义|
|---|---|
|owner|本次注入会话的归属标识，用于防止不同控制者互相清理|
|audit|按rank检查活跃hook、租约、快照及其他资源是否清零|
|rank|同一TP组中一个Worker的编号；本组合是两个rank|
|L3|精确组合的资格登记层；日常效果通过不等于登记完成|
|KIT|固定请求、图片、检查工具及原件索引的交付包|
|CFE|dcat的命令映射配置，生成CFE不等于登记能力|
|持久类|权重或KV等区域需要追踪原字节及恢复，直到生命周期结束或clean|
|瞬时类|在某次算子输入/输出或包装边界作用；开启后后续符合条件的调用仍会注入|
|结构化非有限值|产品识别到NaN/Inf后返回可读状态，而非正常概率JSON|
|审查迁移|执行路径未受影响且字节证明成立时，把旧实测证据关联到候选；不是一次新的实机运行|

### 9.2 版本、证据与未覆盖项
产品为 blue-b3-text-20261206-rc1，发行提交54c8512545b602322204b4bf88ada03124653781，源码cf6dc0ace9641661fad41982645acf390dadb2ca。标签对象与提交号不同，不用标签对象SHA充当源码提交。

[产品ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/54c8512545b602322204b4bf88ada03124653781/releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip) SHA256：a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a。

[组合配置KIT](https://github.com/spike677/vllm_ascend_op_fi/raw/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip) SHA256：56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85。KIT提供固定请求和检查工具；本说明采用手工curl，不使用旧截图工具的infer_sequence流程。

[测试报告与33项原件](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)包含实际截图、命令及SHA。在线正式入口地址待负责人确认，本分支只是审阅交付地址。


实测组合：A2 910B4、Qwen3.8-27B W8A8、TP2、eager；openEuler 20.03 LTS-SP3，内核4.19.90-2112.8.0.0131.oe1.aarch64；驱动25.5.0.b060、固件7.8.0.5.201；CANN9.1.0；torch2.10.0+cpu与torch_npu2.10.0.post4；vLLM0.26.0、vLLM-Ascend0.26.0rc1。版本来自测试报告只读采集。



rc1未验证图模式、PP/DP/EP、MoE和TP4实机。复制/行列切分类在TP非2的CPU候选路径可以显示未验证环境，词表、KV归属、通信、批内共享保持不适用；这不构成TP4实测许可结论。65项L3登记在文档基准时点未完成，后续结果不能自动修改rc1资格。

rc2 layer/count/seed参数开放仅设计。训练运行时注入、KL/MSE/熵、CATEye自动关联未实现；NLL/PPL不在33项截图验证范围。第28行当前是Attention输出衰减效果代理，未实现真实denominator replay；第39行限制局部累加的结果代理，不宣称硬件累加器真实溢出。第6/22/41行输出变化不自动等于答案错误。


### 9.3 修订记录

2026-12-06修订2：改为操作手册；逐项核对65项日常结果，分开完整检查与日常分母；修正KV错位等非有限项；补CFE接线、环境变量、API限制、性能、配置恢复和常见问题。MD与Word同步。训练第6章内容保持修订1原文，等待黄区实际版本回传；产品、Native及已发布报告不变。
