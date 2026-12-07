# 文档合入与dcat集成说明

本批仅更新文档，不修改产品包、标签或LATEST。分支codex/b3-docs-20261206，交付文件按SHA256SUMS校验。使用说明只呈现正式dcat的一种用法；本文件供集成者处理CFE、入口兼容及验证。

## 1 文档合入范围

使用说明V0.5.0新增appendix-v050一页附录，不替换原AI框架章节；在线正文使用user-guide。training-configuration与使用说明第6章保持同一口径。系统设计6.2按design-supplement的建议编号合入，其中6.2.8已按实际安装版本核对摘要更新。只保留测试流程图，不加组网图。

负责人仍需选定正式在线地址。原始产品与33项报告不变；65项结果包含历史证据迁移，不能写成同一窗口重测或已经授予L3资格。训练ZIP尚未取得，不能把摘要写成原件审查通过。

## 2 集成步骤

先按代码包README校验、解压，在目标服务容器里执行scripts/check_environment.sh，通过后再执行scripts/install_product.sh。产品ZIP保留原字节，内含的历史检查资料不用重新执行。安装在与产品配套的环境中进行；runtime-requirements.json是环境要求，不是自动下载依赖的脚本。原生库仅支持本包核对的aarch64环境，不能在x86上声称完成Native运行验证。


### 2.1 先确定registry入口方案

CFE模板固定调用dcatpfi-registry，而现有B.2也占用这个名字；新实现入口为dcatpfi-b3-registry。以下两种方案由黄区选择并记录，当前未替其修改任何入口：

|方案|处理方式|需要验证的边界|
|---|---|---|
|A 新版统一接管原名|让dcatpfi-registry成为统一入口；按明确名字路由到新旧实现，或在确认旧功能全部迁移后接管|直接转调B.3的包装不能支持旧B.2名字，不能未经验证覆盖全局入口。旧功能仍在用时须保留其路由|
|B 新功能使用独立入口|只把新增CFE段的可执行名写成dcatpfi-b3-registry，原入口和旧段保持不变|先验证正式ELF接受该模板及PATH可见性。现有蓝区模拟器严格限定dcatpfi-registry，不能拿它直接证明此方案；若模拟器也要支持新名，另立显式修改并复测|

选定方案后保存最终CFE、入口脚本或程序的路径与SHA，纳入安装说明。用户仍只运行dcat的list/show/inject/query/clean，不能让用户自己选择底层入口。包内registry-wrapper-example.sh只用于隔离测试，不代替A/B方案，不应默认覆盖旧入口。

### 2.2 CFE生成、检查、追加和回退

在装有产品wheel的环境中执行。设置MERGE_CFE="$CODE_DIR/scripts/merge_cfe.py"；DCAT_DIR是本次专用目录，MERGE_CFE是冻结源码tools/merge_cfe.py的路径。首次接入时把现有ELF和cfe.cnf复制到专用目录；不要直接覆盖正在使用的配置。没有旧配置的模拟器场景可创建空cfe.cnf。先指定路径，再执行：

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

registry入口仅按2.1节A/B方案选择。恢复CFE时复制本次备份，并恢复对应入口配置；追加CFE不授予验收资格。

### 2.3 把控制地址传到正式dcat

在调用ELF的环境export DCAT_B3_URL，再启动dcat。确认registry子进程继承该值；若包装脚本切换用户、venv或进入容器，必须显式传递，不能依赖旧终端残留值。测试HTTP端口和服务端DCAT_B3_PORT应指向同一实例。记录readiness、两rank audit与进程身份，防止连到另一个仍健康的端口。

需要回退时停止新增功能流量，先完成正在生效故障的clean；再恢复备份CFE、原registry入口和PATH，校验备份SHA。不要以还原CFE替代故障恢复。

### 2.4 环境预检与适配缺口

check_environment.sh比较的是已验证组合的元数据与文件身份，不执行dlopen、NPU命令或模型前向。默认Driver/Firmware路径为/usr/local/Ascend/driver/version.info、/usr/local/Ascend/firmware/version.info；容器若看不到，应只读挂入宿主对应文件，可用--driver-version-file、--firmware-version-file指定挂载后的路径。缺记录返回UNKNOWN/退出1；不是环境兼容通过。不要挂设备来完成此检查。使用当前Python环境的包元数据；可用PYTHON指定实际服务解释器。

CANN优先读取当前ASCEND_HOME_PATH/ASCEND_TOOLKIT_HOME里的安装记录；否则仅检查常规latest/cann路径。存在多版本或记录不唯一时拒绝自动选择，用--cann-version-file指定实际启用版本的原始记录。--native-dir指定实际部署库目录。脚本默认runtime-requirements.json包含冻结组合的精确驱动、固件及软件版本；比较不同不表示该组合必然不兼容，只表示没有与本次基线匹配。

已验证镜像的vLLM显示版本为0.26.0，发行元数据为0.26.0+empty；预检按后者精确比较，不删除或忽略后缀。

预检返回0表示10项元数据/SHA一致；返回1表示不一致或未取得；返回2表示配置文件或参数错误。模型制品、910B型号、TP2/eager、源码差异、算子签名和真实消费/恢复仍须另核对。CANN 9.1.0搭配其他驱动（包括目标现场的26.1.0）不由这个脚本推定兼容，部署方需保存官方对应版本兼容表及现场结论。910B3不是rc1已实测的910B4，不能按aarch64相同直接登记。

原生构建缺口：build_native_regions.py只覆盖libdcat_postwrite.so，当前交付没有libb3_hccl_quant.so的构建工具。不得把postwrite脚本当成HCCL构建入口。多镜像适配包尚未产品化，放到v1.1软件栈适配：识别环境→选择或构建库→核对源码/算子/布局→实测受影响路径→发布.so、构建记录、依赖清单、SHA及验证范围。后续0.30组合属于适配工作，本轮不实现、不改rc1。

## 3 集成验收

用合入后的正式dcat，按使用说明第1章从list、show、基线、inject、故障、query、clean、恢复到audit跑一遍。对照的是用户看到的命令、回显和退出码；模拟器已通过不等于ELF已验证。

|步骤|记录和判定|
|---|---|
|列表与show|65个公开名均可找到；名称、位置、状态与使用说明一致|
|基线→inject→故障→query|每条命令保存stdout、stderr和退出码；真实请求命中、消费与故障效果有证据|
|clean→恢复→audit|clean退出码0，恢复响应与基线相同，两个rank审计归零|
|终端与脚本输出|分别记录终端末行及重定向输出；核对“详情：路径”和JSON_FILE=路径是否与当前脚本契约一致，路径可读、JSON有效|
|拒绝与异常输出|核对结构化拒绝的exit 4及内部/恢复错误的exit 5，不把未知状态记成成功；保留各rank原因|
|旧入口兼容|按所选方案回归仍在用的旧CFE条目，确认没有被新增入口遮蔽|
|回显差异|逐条对照使用说明示例，差异原样回传；以正式dcat实际回显为准更新MD与Word，不要求现场伪造一致输出|

记录退出码时，命令结束立即保存$?，不要被后续echo或管道覆盖。若使用tee，保存PIPESTATUS[0]。先保留终端原始回显，再做单独的脚本输出检查；不能用同一个非终端输出代替终端行为。

验收回传：所选入口方案、最终CFE/入口SHA、控制地址传递方式（脱敏）、逐命令输出和退出码、推理三阶段原件、audit、JSON_FILE行为和差异表。当前正式ELF集成仍待这一轮实测；一致时使用说明不再改变操作方式，不一致时先修正示例再交付用户。

## 4 服务管理员启动参考

以下是已验证启动记录的参数化转写，供集成者配置专用实例；不是给最终用户的第二种命令入口。

### 4.1 安装与启动环境

模型只读挂载。产品和示例请求包的下载与SHA见使用说明附录。按代码包dependencies.json校验三个基础wheel，按runtime-requirements.json准备框架环境，所有产品导入来自安装目录。下列路径变量由部署者指定，没有默认路径：MODEL_DIR（管理员提供的只读Qwen3.8 W8A8模型目录）、DEPENDENCY_WHEELS（INSTALL_WORK/baseline/wheels）、CANDIDATE_DIR（INSTALL_WORK/candidate）、NATIVE_DIR（CODE_DIR/native）、CANN_ENV（当前镜像的CANN环境脚本，通常/usr/local/Ascend/cann/set_env.sh）、EVIDENCE_DIR（新的可写输出目录）。SERVICE_PORT须选空闲端口，LOOPBACK_HOST设为127.0.0.1。

```bash
 : "${CODE_DIR:?请设置代码包绝对路径}"
: "${INSTALL_WORK:?请设置已完成安装的产品解压目录}"
: "${MODEL_DIR:?请设置模型只读目录}"
: "${SERVICE_PORT:?请设置本次服务端口}"
: "${EVIDENCE_DIR:?请设置新的证据输出目录}"
DEPENDENCY_WHEELS="$INSTALL_WORK/baseline/wheels"
CANDIDATE_DIR="$INSTALL_WORK/candidate"
NATIVE_DIR="$CODE_DIR/native"
CANN_ENV="${CANN_ENV:-/usr/local/Ascend/cann/set_env.sh}"
mkdir -p "$EVIDENCE_DIR"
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

### 4.2 文本服务与组合服务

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


## 5 旧名对照

公开名精确匹配。下表用于迁移文档和CFE，不意味着旧名自动作为别名接受；新旧入口兼容由第2节所选方案实现。

|公开名|B.2旧名|库行|
|---|---|---|
|weight.requant_bias|external.row2_faulty_requant|2|
|weight.sign_corruption|external.row2_param_perturb|2|
|activation.swiglu_precision|3.act_fn_output_mantissa3_round|3|
|rope.position_clip|external.row6_rope_clip4096|6|
|projection.input_attenuation|external.module_input_gain|7|
|mlp.contribution_loss|external.mlp_output_rows|7|
|quant.saturation|external.quant_result_saturation|9|
|quant.batch_scale_crowding|quant.batch_shared_scale|10|
|quant.scale_overestimate|10.qmm_pertoken_scale_gain|10|
|quant.activation_requant|11.faulty_requant_half|11|
|lm_head.vocabulary_collapse|external.row12_lm_head_weight|12|
|kv.key_quant.int4.token_post|external.row14_int8_token_post|14|
|kv.key_quant.int4.head_post|external.row14_int8_head_post|14|
|kv.key_quant.fp8_coarse.token_post|external.row14_fp8_token_post|14|
|kv.key_quant.fp8_coarse.head_post|external.row14_fp8_head_post|14|
|kv.key_quant.int4.token_pre|external.row14_int8_token_pre_saturating|14|
|kv.key_quant.int4.head_pre|external.row14_int8_head_pre_saturating|14|
|kv.key_quant.fp8_coarse.token_pre|external.row14_fp8_token_pre_saturating|14|
|kv.key_quant.fp8_coarse.head_pre|external.row14_fp8_head_pre_saturating|14|
|attention.alias_write_loss|15.alias_detach|15|
|vision.compute_precision|20.operator_input_precision_transform.to_fp16；external.conv3d_compute_downcast；external.conv3d_internal_recompute|16、20、32|
|vision.spatial_padding|17.spatial_padding|17|
|vision.output_gain|external.conv3d_output_gain|17|
|norm.output_gain|18.api_half|18|
|lm_head.accumulation_precision|external.row19_bf16_reverse_splitk|19|
|projection.input_buffer_swap|20.buffer_substitute|20|
|vision.operand_quant|20.operator_input_precision_transform；20.operator_input_precision_transform.bits2；20.operator_input_precision_transform.bits4|20|
|weight.scale_corruption|external.row21_param_perturb|21|
|rope.position_row_swap|22.wrong_row|22|
|projection.nonfinite|39.output_proxy|23|
|sampling.noise_bias|external.row24_exponential_noise|24|
|attention.destination_misdirect|26.fia_destination|26|
|attention.denominator_proxy|28.fia.query_partition_proxy|28|
|norm.variance_over|18.variance_over4|30|
|norm.variance_under|18.variance_under4|30|
|quant.scale_transfer_corruption|31.scale_transfer_break|31|
|quant.requant_path|31.dequant_requant_path|31|
|vision.input_quant|32.conv3d_input_e4m3range_fakequant|32|
|quant.rounding_bias|external.row37_rounding_trunc|37|
|comm.allreduce_quant.entry|external.row38_entry_int8|38|
|comm.allreduce_quant.native|external.row38_hccl_int8|38|
|matmul.accumulation_range|39.matmul_range|39|
|kv.misdirect.in_block|external.row40_in_block|40|
|kv.misdirect.cross_block|external.row40_cross_block|40|
|kv.tail_corruption|41.tail_column|41|
|weight.bitflip_sign|无|通用|
|weight.zero|无|通用|
|weight.random|无|通用|
|weight.precision|无|通用|
|activation.bitflip_sign|无|通用|
|activation.bitflip_exponent|无|通用|
|activation.zero|无|通用|
|activation.nan|无|通用|
|activation.inf|无|通用|
|activation.random|无|通用|
|activation.precision|无|通用|
|kv.bitflip_sign|无|通用|
|kv.bitflip_exponent|无|通用|
|kv.zero|无|通用|
|kv.nan|无|通用|
|kv.random|无|通用|
|kv.precision|无|通用|
|logits.nan|无|通用|
|logits.inf|无|通用|
|logits.random|无|通用|
