# 精度故障注入使用说明

版本：B.3 rc1文档修订1，2026-12-06。本文替换旧 user-guide-draft.md 的使用指导。适用于日常注入，不将正在进行的验收登记或v1.1开发结果混入rc1。

## 1 概述与版本

使用dcat控制故障，使用推理API观察结果。典型流程是基线推理 → inject → 故障推理与query → clean → 恢复推理与审计。配置故障另通过修改配置副本、重启服务实现，不能用clean撤销。

产品为 blue-b3-text-20261206-rc1，发行提交54c8512545b602322204b4bf88ada03124653781，源码cf6dc0ace9641661fad41982645acf390dadb2ca。标签对象与提交号不同，不用标签对象SHA充当源码提交。

[产品ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/54c8512545b602322204b4bf88ada03124653781/releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip) SHA256：a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a。

[组合配置KIT](https://github.com/spike677/vllm_ascend_op_fi/raw/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip) SHA256：56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85。KIT提供固定请求和检查工具；本说明采用手工curl，不使用旧截图工具的infer_sequence流程。

[测试报告与33项原件](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)包含实际截图、命令及SHA。在线正式入口地址待负责人确认，本分支只是审阅交付地址。

## 2 环境与启动

实测组合：A2 910B4、Qwen3.8-27B W8A8、TP2、eager；openEuler 20.03 LTS-SP3，内核4.19.90-2112.8.0.0131.oe1.aarch64；驱动25.5.0.b060、固件7.8.0.5.201；CANN9.1.0；torch2.10.0+cpu与torch_npu2.10.0.post4；vLLM0.26.0、vLLM-Ascend0.26.0rc1。版本来自测试报告只读采集。

### 2.1 共同准备

模型制品只读挂载。解压并校验产品和KIT的manifest；按照candidate/dependencies.json准备匹配的依赖wheel。容器安装只使用安装目录，不从开发工作树导入。Native库按SHA核对：postwrite为d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274；HCCL为379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17。缺少匹配依赖时先补齐，不能用同名不同字节替代。

下列路径与端口都由部署者填入。命令是已验证启动记录的参数化转写，不是额外开发的启动工具。产品的控制URL要求本机回环；不要把控制服务暴露到外网。设定SERVICE_PORT为实际端口，SERVICE_URL为相应本机回环HTTP地址。MODEL_DIR、DEPENDENCY_WHEELS、CANDIDATE_DIR、NATIVE_DIR、EVIDENCE_DIR、CANN_ENV和LOOPBACK_HOST均为部署环境变量。

```bash
unset PYTHONPATH
source "$CANN_ENV"
python -m pip install --no-index --no-deps --no-compile "$DEPENDENCY_WHEELS"/*.whl
python -m pip install --no-index --no-deps --no-compile "$CANDIDATE_DIR"/*.whl
export PYTHONDONTWRITEBYTECODE=1 DCAT_B3_KV_ENGINE=1
export DCAT_B3_MODE=daily DCAT_B3_AUTHORITY=dedicated-candidate
export DCAT_B3_PORT="$SERVICE_PORT" DCAT_B3_URL="$SERVICE_URL"
export DCAT_B3_NATIVE_LIBRARY="$NATIVE_DIR/libdcat_postwrite.so"
export DCAT_B3_NATIVE_SHA256=d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1
export VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP="$LOOPBACK_HOST" GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120
export OMP_NUM_THREADS=4 TASK_QUEUE_ENABLE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
python -c 'import acl; import vllm_ascend.worker.worker'
dcatpfi-b3-registry export-cfe --output "$EVIDENCE_DIR/b3.cfe"
```

ASCEND_RT_VISIBLE_DEVICES在已验证容器内未设；物理设备由容器启动时的映射确定。CANN overlay若需要只读挂载原路径，必须来自同一镜像原字节并校验；不能替换为其他版本库。CFE追加前先检查名字冲突。黄区使用自己的ELF；截图使用模拟入口，两者命令形式一致，ELF移植另行验收。

### 2.2 文本配置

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

### 2.3 组合配置

在共同准备之后，设置下列HCCL环境。沿用文本命令，将max-num-seqs改为8，limit-mm-per-prompt改为image=1/video=0，并加入 --mm-processor-cache-gb 0；其余参数保持一致。组合实例依次运行视觉、B8、8K、通信，不在同一实例并行启用多个故障。

```bash
export DCAT_B3_HCCL_LIBRARY="$CANDIDATE_DIR/native/libb3_hccl_quant.so"
export DCAT_B3_HCCL_SHA256=379dd77ff495c68893cf991f9a31e8878ab7d4b76745382764f82d6a497d8c17
export LD_PRELOAD="$DCAT_B3_HCCL_LIBRARY"
```

两种服务健康后都先执行bootstrap与audit，确认两个rank响应、owner为空且资源归零，才开始截图或注入：

```bash
curl -fsS "$SERVICE_URL/health"
curl -fsS -H 'Content-Type: application/json' "$SERVICE_URL/b3/control" -d '{"action":"bootstrap"}'
curl -fsS -H 'Content-Type: application/json' "$SERVICE_URL/b3/control" -d '{"action":"audit"}'
```

## 3 运行时注入操作

### 3.1 名称和命令

公开名精确匹配，B.2旧名只用于对照，不作为别名接受。固定参数来自配方；rc2的layer/count/seed开放仍仅设计。下例选择权重量化偏移：

```bash
NAME=weight.requant_bias
dcat "list"
dcat "show $NAME"
# 先完成下节baseline请求，再执行inject。
dcat "inject $NAME"
# 完成fault请求后再查询。
dcat "query $NAME"
dcat "clean $NAME"
```

每次开启一个机制。inject成功后故障持续作用于后续合规请求，直到clean。query保留请求数、调度帧数、应用次数和失败数；完整两rank计数与身份见JSON。终端末行为“详情”，脚本使用JSON_FILE。clean成功表示产品清理完成，仍须按相同请求验证业务恢复。

### 3.2 手工推理：4 token后8 token

在KIT requests目录选择对应公开名的4/8请求原件，以REQUEST4和REQUEST8指定，SHA与KIT manifest一致；不要从回答重新拼prompt。请求包含model=acceptance、seed42和对应生成长度。普通请求temperature=0；采样噪声项使用KIT已审定非零温度，不能统一改成0。OUT为本项新证据目录。

```bash
mkdir -p "$OUT"
STAGE=baseline
curl -sS -H 'Content-Type: application/json' "$SERVICE_URL/v1/completions" \
  --data-binary @"$REQUEST4" -o "$OUT/$STAGE-4.json" -w 'HTTP=%{http_code}
'
jq '{status,reason,choices:[.choices[]? | {index,text,finish_reason}]}' "$OUT/$STAGE-4.json"
curl -sS -H 'Content-Type: application/json' "$SERVICE_URL/v1/completions" \
  --data-binary @"$REQUEST8" -o "$OUT/$STAGE-8.json" -w 'HTTP=%{http_code}
'
jq '{status,reason,choices:[.choices[]? | {index,text,finish_reason}]}' "$OUT/$STAGE-8.json"
```

baseline完成后inject，将STAGE改为fault并执行同一对curl，然后query；clean后将STAGE改为restored，再执行同一对curl。检查每条HTTP状态和JSON；只有经产品归因的NONFINITE_RESULT可作为非有限效果，普通HTTP错误不得当作效果通过。

### 3.3 特殊组

视觉：用KIT图片请求，调用 /v1/chat/completions，显示choices[].message.content。每次curl之前调用POST /reset_encoder_cache；三个阶段的4/8共六次请求都要重置，不能只在首次重置。若重置失败停止该项。

```bash
curl -fsS -X POST "$SERVICE_URL/reset_encoder_cache"
curl -sS -H 'Content-Type: application/json' "$SERVICE_URL/v1/chat/completions" \
  --data-binary @"$REQUEST4" -o "$OUT/$STAGE-4.json" -w 'HTTP=%{http_code}
'
jq '{status,reason,choices:[.choices[]? | {index,text:.message.content,finish_reason}]}' "$OUT/$STAGE-4.json"
```

随后再重置并发送REQUEST8。B8：每阶段发两次八题批量请求，第一次max_tokens=4，完成后第二次max_tokens=8；不得改为八条串行单题，核对实际合批与query消费。按choice index对齐八题。8K：使用包内跨4096位置的长prompt，保持8192容量。通信：使用组合实例和匹配HCCL库，检查两个rank都命中真实通信；不能以单rank模拟替代。

### 3.4 恢复核对与审计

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

### 3.5 返回码与异常处理

|返回|含义|处理|
|---|---|---|
|0|控制操作完成|继续下一阶段；clean后仍核对恢复响应与审计|
|4|契约拒绝|查看拒绝码；所有rank未改动且service_healthy时可继续；不要接管其他owner|
|5|内部错误或恢复未证实|保留JSON、服务日志、rank审计；查看recovery_required和暂停原因|
|recovery_required=true|状态不再可信，服务隔离|停止业务流量，不重复inject；按产品提示进行安全clean，无法完成则重启专用实例；重启另记，不能记为clean通过|

超时或卡死不自动重放算子、不改原件，不凭health存活推断权重或KV已恢复。仅停止本任务实例；设备释放和隔离撤销由窗口控制者执行。配置启动进程exit1与上述dcat返回码不同。

## 4 公开能力目录（65项）

以下逐项来自rc1公开名表、固定配方及组合KIT日常结果。日常实测范围为文本56、视觉5、B8 1、8K 1、通信2；文本含审查迁移，不是65项都在同一窗口重跑。库行与公共编号不是同一套编号；“通用”不占故障库行。表中预期现象是可观察方向，具体prompt是否变化以原件为准。精确配方与SHA见catalogue-65.json。

### 权重

**weight.requant_bias：权重量化偏移**

库行：2。B.2旧名：external.row2_faulty_requant。

位置：全注意力输出投影（attention.output_projection）。作用：改写量化权重值。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.sign_corruption：权重符号翻转**

库行：2。B.2旧名：external.row2_param_perturb。

位置：全注意力输出投影（attention.output_projection）。作用：翻转选中权重的符号位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.scale_corruption：权重尺度损坏**

库行：21。B.2旧名：external.row21_param_perturb。

位置：全注意力输出投影（attention.output_projection）。作用：改写量化权重的尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.bitflip_sign：权重符号位翻转**

库行：通用能力。B.2旧名：无。

位置：全注意力输出投影（attention.output_projection）。作用：翻转选中值的符号位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.zero：权重置零**

库行：通用能力。B.2旧名：无。

位置：全注意力输出投影（attention.output_projection）。作用：将作用范围内的值置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.random：权重随机值**

库行：通用能力。B.2旧名：无。

位置：全注意力输出投影（attention.output_projection）。作用：使用独立且可重现的随机值替换。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**weight.precision：权重精度降低**

库行：通用能力。B.2旧名：无。

位置：全注意力输出投影（attention.output_projection）。作用：降低作用范围内数值的精度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 激活

**activation.swiglu_precision：激活精度降低**

库行：3。B.2旧名：3.act_fn_output_mantissa3_round。

位置：SwiGLU 输出（decoder.swiglu_output）。作用：截去 SwiGLU 输出的尾数位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**mlp.contribution_loss：MLP 贡献丢失**

库行：7。B.2旧名：external.mlp_output_rows。

位置：MLP 输出（decoder.mlp_output）。作用：将 MLP 输出置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.bitflip_sign：激活符号位翻转**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：翻转选中值的符号位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.bitflip_exponent：激活指数位翻转**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：翻转选中值的最高指数位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.zero：激活置零**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：将作用范围内的值置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.nan：激活NaN**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：将选中值写为 NaN。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.inf：激活正无穷**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：将选中值写为正无穷。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.random：激活随机值**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：使用独立且可重现的随机值替换。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**activation.precision：激活精度降低**

库行：通用能力。B.2旧名：无。

位置：归一化与 SwiGLU 激活（decoder.generic_activation）。作用：降低作用范围内数值的精度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### RoPE

**rope.position_clip：位置索引截断**

库行：6。B.2旧名：external.row6_rope_clip4096。

位置：旋转位置编码调用点（attention.rope）。作用：将超出阈值的位置索引截断。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：8k，A2/TP2/eager；状态：日常实测，L3未完成。

**rope.position_row_swap：位置行错位**

库行：22。B.2旧名：22.wrong_row。

位置：旋转位置编码调用点（attention.rope）。作用：替换旋转位置编码使用的索引行。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 投影

**projection.input_attenuation：投影输入衰减**

库行：7。B.2旧名：external.module_input_gain。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：缩小投影算子的输入。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**projection.input_buffer_swap：输入缓冲区替换**

库行：20。B.2旧名：20.buffer_substitute。

位置：残差输入投影（decoder.native_residual_projection）。作用：替换量化矩阵乘实际读取的输入。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**projection.nonfinite：投影非有限值**

库行：23。B.2旧名：39.output_proxy。

位置：末层 MLP 输出投影（decoder.final_mlp_output_projection.last_valid_token）。作用：将末个有效 token 的投影输出写为正无穷。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**matmul.accumulation_range：累加范围受限**

库行：39。B.2旧名：39.matmul_range。

位置：本地列切分投影（decoder.local_column_projection）。作用：限制量化矩阵乘的累加范围。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 量化

**quant.saturation：量化饱和**

库行：9。B.2旧名：external.quant_result_saturation。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：缩小量化尺度，使大值饱和。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.batch_scale_crowding：批内尺度挤压**

库行：10。B.2旧名：quant.batch_shared_scale。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：批内共享量化尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：b8，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.scale_overestimate：量化尺度偏大**

库行：10。B.2旧名：10.qmm_pertoken_scale_gain。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：增大量化尺度，降低数值分辨率。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.activation_requant：激活重量化**

库行：11。B.2旧名：11.faulty_requant_half。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：改写激活量化结果。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.scale_transfer_corruption：量化尺度传递错误**

库行：31。B.2旧名：31.scale_transfer_break。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：改变传给量化消费者的尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.requant_path：重量化路径错误**

库行：31。B.2旧名：31.dequant_requant_path。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：改变量化结果的重量化路径。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**quant.rounding_bias：舍入偏置**

库行：37。B.2旧名：external.row37_rounding_trunc。

位置：动态量化投影（decoder.dynamic_quant_projection）。作用：对量化值使用向下舍入。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 权重 / LM-head

**lm_head.vocabulary_collapse：词表权重坍塌**

库行：12。B.2旧名：external.row12_lm_head_weight。

位置：词表投影（decoder.lm_head）。作用：将指定 token 对应的权重行置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**lm_head.accumulation_precision：累加精度降低**

库行：19。B.2旧名：external.row19_bf16_reverse_splitk。

位置：词表投影（decoder.lm_head）。作用：降低词表投影的累加精度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### KV

**kv.key_quant.int4.token_post：Key 整数量化 int4.token_post**

库行：14。B.2旧名：external.row14_int8_token_post。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 token量化新 Key，使用旋转后尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.int4.head_post：Key 整数量化 int4.head_post**

库行：14。B.2旧名：external.row14_int8_head_post。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 head量化新 Key，使用旋转后尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.fp8_coarse.token_post：Key 浮点量化 fp8_coarse.token_post**

库行：14。B.2旧名：external.row14_fp8_token_post。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 token量化新 Key，使用旋转后尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.fp8_coarse.head_post：Key 浮点量化 fp8_coarse.head_post**

库行：14。B.2旧名：external.row14_fp8_head_post。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 head量化新 Key，使用旋转后尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.int4.token_pre：Key 整数量化 int4.token_pre**

库行：14。B.2旧名：external.row14_int8_token_pre_saturating。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 token量化新 Key，使用旋转前尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.int4.head_pre：Key 整数量化 int4.head_pre**

库行：14。B.2旧名：external.row14_int8_head_pre_saturating。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 head量化新 Key，使用旋转前尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.fp8_coarse.token_pre：Key 浮点量化 fp8_coarse.token_pre**

库行：14。B.2旧名：external.row14_fp8_token_pre_saturating。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 token量化新 Key，使用旋转前尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.key_quant.fp8_coarse.head_pre：Key 浮点量化 fp8_coarse.head_pre**

库行：14。B.2旧名：external.row14_fp8_head_pre_saturating。

位置：全注意力缓存（attention.new_key_all_layers）。作用：按 head量化新 Key，使用旋转前尺度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.misdirect.in_block：KV 写入错位**

库行：40。B.2旧名：external.row40_in_block。

位置：全注意力缓存（attention.new_key_all_layers）。作用：将新 Key 写入其他受控槽位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.misdirect.cross_block：KV 写入错位**

库行：40。B.2旧名：external.row40_cross_block。

位置：全注意力缓存（attention.new_key_all_layers）。作用：将新 Key 写入其他受控槽位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.tail_corruption：KV 尾部损坏**

库行：41。B.2旧名：41.tail_column。

位置：全注意力缓存（attention.new_key_all_layers）。作用：将新 Value 的尾部元素置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.bitflip_sign：Key符号位翻转**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：翻转选中值的符号位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.bitflip_exponent：Key指数位翻转**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：翻转选中值的最高指数位。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.zero：Key置零**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：将作用范围内的值置零。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.nan：KeyNaN**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：将选中值写为 NaN。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.random：Key随机值**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：使用独立且可重现的随机值替换。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**kv.precision：Key精度降低**

库行：通用能力。B.2旧名：无。

位置：全注意力缓存（attention.new_key_all_layers）。作用：降低作用范围内数值的精度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### Attention

**attention.alias_write_loss：别名写入丢失**

库行：15。B.2旧名：15.alias_detach。

位置：全注意力后端（attention.full_attention_backend）。作用：将写入转到私有副本，使原缓冲区保留旧值。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**attention.destination_misdirect：注意力目标缓冲区错误**

库行：26。B.2旧名：26.fia_destination。

位置：全注意力后端（attention.full_attention_backend）。作用：改写注意力输出的目标缓冲区。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**attention.denominator_proxy：注意力输出衰减**

库行：28。B.2旧名：28.fia.query_partition_proxy。

位置：全注意力后端（attention.full_attention_backend）。作用：缩小注意力后端输出。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 视觉

**vision.compute_precision：视觉计算精度降低**

库行：16, 20, 32。B.2旧名：20.operator_input_precision_transform.to_fp16, external.conv3d_compute_downcast, external.conv3d_internal_recompute。

位置：视觉 Conv3d（vision.patch_conv3d）。作用：降低视觉卷积的计算精度。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：vision，A2/TP2/eager；状态：日常实测，L3未完成。

**vision.spatial_padding：视觉填充偏移**

库行：17。B.2旧名：17.spatial_padding。

位置：视觉 Conv3d（vision.patch_conv3d）。作用：改变视觉卷积的空间填充。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：vision，A2/TP2/eager；状态：日常实测，L3未完成。

**vision.output_gain：输出放大**

库行：17。B.2旧名：external.conv3d_output_gain。

位置：视觉 Conv3d（vision.patch_conv3d）。作用：放大选定模块的输出。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：vision，A2/TP2/eager；状态：日常实测，L3未完成。

**vision.operand_quant：视觉操作数量化**

库行：20。B.2旧名：20.operator_input_precision_transform, 20.operator_input_precision_transform.bits2, 20.operator_input_precision_transform.bits4。

位置：视觉 Conv3d（vision.patch_conv3d）。作用：量化视觉卷积的操作数。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：vision，A2/TP2/eager；状态：日常实测，L3未完成。

**vision.input_quant：视觉输入量化**

库行：32。B.2旧名：32.conv3d_input_e4m3range_fakequant。

位置：视觉 Conv3d（vision.patch_conv3d）。作用：量化视觉卷积的输入。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：vision，A2/TP2/eager；状态：日常实测，L3未完成。

### Norm

**norm.output_gain：输出放大**

库行：18。B.2旧名：18.api_half。

位置：注意力前后归一化（decoder.input_and_post_attention_norm）。作用：放大选定模块的输出。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**norm.variance_over：归一化方差偏大**

库行：30。B.2旧名：18.variance_over4。

位置：注意力前后归一化（decoder.input_and_post_attention_norm）。作用：缩小归一化输出。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**norm.variance_under：归一化方差偏小**

库行：30。B.2旧名：18.variance_under4。

位置：注意力前后归一化（decoder.input_and_post_attention_norm）。作用：放大归一化输出。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 采样

**sampling.noise_bias：采样噪声偏置**

库行：24。B.2旧名：external.row24_exponential_noise。

位置：采样器（sampler.exponential_noise）。作用：改变采样器使用的指数噪声。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

### 通信

**comm.allreduce_quant.entry：通信精度降低（通信入口）**

库行：38。B.2旧名：external.row38_entry_int8。

位置：TP 通信缓冲区（tp.collective_buffers）。作用：量化真实通信操作读取的发送缓冲区。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：communication，A2/TP2/eager；状态：日常实测，L3未完成。

**comm.allreduce_quant.native：通信精度降低（原生HCCL）**

库行：38。B.2旧名：external.row38_hccl_int8。

位置：TP 通信缓冲区（tp.collective_buffers）。作用：量化真实通信操作读取的发送缓冲区。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：communication，A2/TP2/eager；状态：日常实测，L3未完成。

### Logits

**logits.nan：logitsNaN**

库行：通用能力。B.2旧名：无。

位置：logits（decoder.logits）。作用：将选中值写为 NaN。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**logits.inf：logits正无穷**

库行：通用能力。B.2旧名：无。

位置：logits（decoder.logits）。作用：将选中值写为正无穷。预期：可归因非有限logits或结构化非有限结果。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

**logits.random：logits随机值**

库行：通用能力。B.2旧名：无。

位置：logits（decoder.logits）。作用：使用独立且可重现的随机值替换。预期：回答或数值变化；短回答可能不变，不能保证每题触发。已验证配置：text，A2/TP2/eager；状态：日常实测，L3未完成。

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

## 7 限制与未覆盖

rc1未验证图模式、PP/DP/EP、MoE和TP4实机。复制/行列切分类在TP非2的CPU候选路径可以显示未验证环境，词表、KV归属、通信、批内共享保持不适用；这不构成TP4实测许可结论。65项L3登记在文档基准时点未完成，后续结果不能自动修改rc1资格。

rc2 layer/count/seed参数开放仅设计。训练运行时注入、KL/MSE/熵、CATEye自动关联未实现；NLL/PPL不在33项截图验证范围。第28行当前是Attention输出衰减效果代理，未实现真实denominator replay；第39行限制局部累加的结果代理，不宣称硬件累加器真实溢出。第6/22/41行输出变化不自动等于答案错误。

## 8 修订记录

2026-12-06：基于冻结rc1、组合KIT和已归档33项截图重写；补65个公开名、两种启动配置、手工curl、配置实验、训练源码依据及恢复说明。保留原报告与截图，不改变产品代码。旧草稿仅保留历史用途，当前使用指引以本文为准。
