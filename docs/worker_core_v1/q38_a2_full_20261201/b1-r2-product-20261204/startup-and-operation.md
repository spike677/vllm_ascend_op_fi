# B.1-r2 接入与截图操作（候选，待实机结果闭合）

本文件描述实际产品入口，不使用 `b1_demo_controller.py` 启动业务服务。验收控制器只负责有界卡位窗口与保存证据，不属于用户接入依赖。正式扩展类固定为 `demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension`。

## 1. 安装与信任边界

三个产品 wheel 安装在 vLLM 容器和宿主 Python 环境；测量 wheel 是单独可选件，以下演示安装它。Native 三个 ELF 沿用 r1，安装前必须核对发行清单中的 SHA。实际命令中的 `/opt/dcatpfi-r2/release` 是已解压并校验的 r2 交付目录。

现场推荐从本版 `tools/host_setup.sh` 重新开始。先核对交付索引的 ZIP 和 manifest SHA，然后执行（清单 SHA 使用交付索引中确认的值）：

```sh
sh /opt/dcatpfi-r2/release/tools/host_setup.sh \
  --release /opt/dcatpfi-r2/release --manifest-sha256 '填入交付索引中已核对的清单SHA' \
  --dcat-dir /opt/tool_0113/5.10.0-60.18.0.50.oe2203.aarch64/dcat \
  --dcat-sha256 8a4d7145a3019d1dbada804cb5dcaaf10298230c5db6b61446bab73cc0b3a5c8 \
  --venv /opt/dcatpfi-r2/venv --record /opt/dcatpfi-r2/install-record
```

安装器要求新的 venv 和记录目录；备份原 CFE/包装入口，检查全部 SHA，原字节追加 CFE，并生成固定解释器的 dcatpfi-registry。它不启动服务。旧 r1 同名条目须先按已知备份回滚，否则追加冲突照常拒绝。以下 venv/pip 命令用于说明手工安装步骤；使用安装器时无需重复执行这两条。

宿主操作一次即可；后续每行不再 `source row*.env`。在测试中使用独立的 venv、dcat、socket 目录，不覆盖 r1 截图冻结目录。

```sh
python3 -m venv /opt/dcatpfi-r2/venv
/opt/dcatpfi-r2/venv/bin/python -m pip install --no-index --no-deps /opt/dcatpfi-r2/release/wheels/*.whl /opt/dcatpfi-r2/release/optional/*.whl
```

黄区保留自己的 dcat ELF；`dcatpfi-registry` 是在安装时配置好绝对 Python 路径的包装入口，放在 CFE 能找到的 PATH 中。测试验收环境使用同一命令语法的模拟入口。`dcat_compat.py` 位于 wheel 内，其 SHA 因修复而改变；黄区 ELF 不执行这个模拟器文件。

CFE 用 `merge_cfe.py --check` 检查后追加 registered section。如果 r1 的同名条目已追加，先按 r1 保存的备份和 SHA 回滚其自有追加段；不能直接重复追加，也不能删除无关旧内容。旧重复 section 或 mechanism 仅警告并原字节保留；新增名字与旧内容任一名字冲突、新增内容自身重复仍拒绝。按名调用时，目标 section、目标参数或机制映射存在歧义仍拒绝。黄区升级从 `host_setup.sh` 重新开始，重点核对 T1/T2。

vLLM 容器内安装，不把 experiments、build-tools 或源码树放入 PYTHONPATH：

```sh
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-r2 /release/wheels/*.whl /release/optional/*.whl
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}
```

可信初始化是本地启动插件，不是控制 RPC。部署方准备 root 所有、0600 的 `startup-policy.json`，校验 SHA 后在进程启动时指定。文件固定列出 source、两个操作员及其精确 action、物理卡号、登记表路径/SHA、三个 Native 路径。无 action 通配符。也可以由部署方自己的本地插件调用 `register_initializer(callback)`，继续使用原有鉴权回调。公共 RPC 无法创建 authority。

安装后，用交付目录中的配置工具生成私有配置。例如测试验收环境的文本 profile：

```sh
/opt/dcatpfi-r2/venv/bin/python /opt/dcatpfi-r2/release/tools/prepare_deployment.py \
  --release /opt/dcatpfi-r2/release --output /opt/dcatpfi-r2/config/text \
  --profile text_1024_tokens4 --cards 2,5 --source BLUE_COMBINATION --port 18947
```

此命令只读模型无关的发行配置和 Native SHA，不启动服务、不安装许可。现场改为实际物理卡和 `YELLOW_DEDICATED_INSTANCE`；它不会把现场身份改成测试身份。将生成的 `startup-policy.json` 只读挂为容器 `/startup-policy.json`，将发行目录只读挂为 `/release`，实际模型目录只读挂为 `/model`。宿主配置取生成目录中的 `host-config.json`，不要再使用下面示例中的占位路径。

默认插件在没有显式 policy 时不做任何事情。policy 的 SHA 或权限不符则启动拒绝。不要把 Worker 管理 RPC 端口暴露给非可信网络；下列 API 只绑定本机回环，用户侧操作走 root 所有的 Unix socket。

## 2. 完整的 vLLM 启动参数

以下环境变量属于服务启动配置，不是逐行 dcat 的条件。策略文件及 SHA 由本次发行工具生成并写入启动证据；不要手填观测身份。

```sh
unset PYTHONPATH
source /usr/local/Ascend/cann/set_env.sh
unset ASCEND_RT_VISIBLE_DEVICES
export PYTHONPATH=/opt/dcat-r2:${PYTHONPATH:-}
export DCAT_DEPLOYMENT_POLICY=/startup-policy.json
export DCAT_DEPLOYMENT_POLICY_SHA256="$(sha256sum /startup-policy.json | cut -d ' ' -f 1)"
export DCAT_V2_KV_PAGE_PROBE=1 DCAT_V2_KV_PRODUCT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ALLOW_INSECURE_SERIALIZATION=1
export VLLM_HOST_IP=127.0.0.1 GLOO_SOCKET_IFNAME=lo
export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=120 OMP_NUM_THREADS=4
export TASK_QUEUE_ENABLE=0 VLLM_SERVER_DEV_MODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
vllm serve /model --served-model-name acceptance --host 127.0.0.1 --port 18947 \
  --dtype bfloat16 --quantization ascend --tensor-parallel-size 2 \
  --distributed-executor-backend mp --enforce-eager --no-enable-prefix-caching \
  --no-async-scheduling --enable-chunked-prefill --max-model-len 8192 \
  --max-num-batched-tokens 8192 --max-num-seqs 1 --block-size 128 \
  --gpu-memory-utilization 0.8 --seed 42 --trust-remote-code \
  --worker-extension-cls demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension \
  --limit-mm-per-prompt '{"image":0,"video":0}'
```

五类 profile 的独立完整命令见同目录 `manual/text_1024_tokens4.md`、`manual/text_1024_batch8_tokens4.md`、`manual/text_8192_tokens4.md`、`manual/vision_deterministic_64_tokens4.md`、`manual/text_1024_tokens16.md`。参数差异是：文本、8K、通信采用以上参数；B8 仅将 `--max-num-seqs` 改为 8；视觉将 `--limit-mm-per-prompt` 改为 `{"image":1,"video":0}`，追加 `--mm-processor-cache-gb 0 --mm-encoder-tp-mode weights --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":16384}'`。每次只起一个 profile，换项前 clean 并确认审计归零，退出宿主后关旧 API server，确认健康检查对应新进程。

容器仅映射选定的两张卡；测试验收环境为物理卡 2/5。镜像与 CANN 的库映射须匹配发行身份。本环境因 overlay 文件身份问题，把同镜像中的 `libascendcl.so`、`libruntime.so` 的原字节只读挂回原路径，不使用宿主另一套 CANN 替代。挂载前后 SHA 相同，算子实现没有被换掉。交付记录附实际路径和 SHA；部署环境没有该问题时，不照搬本机 workaround。

## 3. census、配置宿主和固定索引

插件在实际模型加载结束后安装本地 authority 和已审查的登记表。然后启动物理宿主上的 `dcatpfi-host`，与 dcat 保持同一 PID 命名空间：

```sh
curl --fail --silent http://127.0.0.1:18947/health
/opt/dcatpfi-r2/venv/bin/dcatpfi-host \
  --config /opt/dcatpfi-r2/config/text/host-config.json \
  --config-sha256 "$(sha256sum /opt/dcatpfi-r2/config/text/host-config.json | cut -d ' ' -f 1)" \
  --evidence-root /opt/dcatpfi-r2/evidence/session-001
```

host-config 是 root 私有文件，包含本 profile 的明确 mechanism 列表、profile 名、登记表路径/SHA、回环 API 地址、模型服务名、操作员、Native postwrite 库路径/SHA；视觉还包含固定图片路径/SHA。宿主先发实际请求采 processed canary token，再执行两 rank census、保存 census 原件并配置各 mechanism。随后逐项调用 capabilities，全部验证通过才生成 ready.json 和固定索引。没有从 CLI 创建许可或伪造 census。

固定索引为 `/run/dcatpfi/current/index.json`，保存机制→socket、effect/inference socket、宿主 PID 代际、socket inode、前端登记文件 SHA。lookup 每次核对；索引只用于寻址，不授予资格。多个服务、索引过期、socket 丢失/替换、登记文件漂移分别结构化拒绝。出现陈旧索引时先核对其原宿主和恢复记录，由管理员处理；工具不自动覆盖或删除另一实例的索引。

```sh
test -f /opt/dcatpfi-r2/evidence/session-001/ready.json
dcat "list fault"
dcat "show 18.variance_under4"
```

## 4. 每行的截图命令顺序

逐行文档中把 `<名字>`、`<推理socket>`、`<本行目录>` 展开为当前服务实际值。socket 可从固定索引的 inference endpoint 核对，不再由逐行环境变量决定 dcat 路由。curl 不带 `--include` 或 logprobs；`Accept: text/plain` 只显示回答。

```sh
dcat "show <名字>"
curl --silent --show-error --unix-socket <推理socket> -H 'Content-Type: application/json' -H 'Accept: text/plain' --data-binary @<本行目录>/request.json http://localhost/v1/completions
dcatpfi-effect baseline <名字> --output <本行目录>/measurement-baseline.json
dcat "inject <名字>"
curl --silent --show-error --unix-socket <推理socket> -H 'Content-Type: application/json' -H 'Accept: text/plain' --data-binary @<本行目录>/request.json http://localhost/v1/completions
npu-smi info
dcatpfi-effect measure <名字> --output <本行目录>/measurement-measure.json
dcat "query <名字>"
dcat "clean <名字>"
curl --silent --show-error --unix-socket <推理socket> -H 'Content-Type: application/json' -H 'Accept: text/plain' --data-binary @<本行目录>/request.json http://localhost/v1/completions
dcatpfi-effect report <名字> --output <本行目录>/measurement-report.json
curl --fail --silent --unix-socket <推理socket> http://localhost/audit
```

截图位置：show 的故障模式；inject 的开启结果；注入期间 npu-smi；三轮回答；report 的七项 NLL/PPL 摘要；clean 与审计归零。每次输出保存独立目录，不覆盖 JSON 原件。

7/14/18 的回答演示沿用 r1 的 32-token 研究演示；测量仍用原 4 题、每题 4 token。正式资格范围和研究演示范围分别标注，不能将研究请求转换成登记资格。B8、8K、通信不执行当前 NLL/PPL 测量，保留真实推理与产品回执，并在报告注明缺少该测量。采样项按采样得分/token 说明，不能把模型 logits 未变写成未注入。

每次 inject 前产品按既有金丝雀策略建立基线，clean 后逐位比较。持久类这期间暂停正常请求入口，用户请求排队，首 token 延迟会增加；金丝雀会出现在服务日志和指标中。注入期间约 0.3–0.4 token/秒属于已观测的工具开销，不作为故障效果或门禁。

msprobe 等工具独立开关：inject 完成后再开采集；采集先停，再 clean；采集期间不执行 inject/clean。此版本不宣称已经验证 msprobe 共存。

## 5. 退出与故障记录

正常顺序为 clean → audit 两 rank 的 leases/owners/bindings/wrappers 全零 → 结束宿主 → 关闭 API server。宿主正常退出仅移除自己代际的索引；CFE、报告、原件保留。`recovery_required` 时停止新流量和新的 inject，保留原件，不把 engine 仍存活当作恢复证明。

npu-smi 和 slog 记录对应注入时间段。设备状态正常只代表该时段观察结果；未读取 slog 时不能写“无相关告警”。DP log/BMC 标注“不涉及”。最终报告逐项区分通过、失败及待负责人手动实跑。新的发布范围见 release-scope-revision.md，不宣称所有 31 行已自动测试通过。

## 6. 三个特殊窗口的证据与发布边界

B8、8K、通信的手动命令分别见 `manual/row10.md`、`manual/row6.md`、`manual/row38.md`。这三个 profile 不提供 NLL/PPL 测量。它们从发行目录复制本次实际请求文件；终端只打印回答，JSON 响应保存在文件中以保留 choice index、token 数和三阶段逐请求关联。八个 prompt 一次提交，不能改成八次串行 curl。

8K 容器还需一个独立、可写的 `/row6-evidence` 挂载和启动变量 `BLUE_ROW6_EVIDENCE=/row6-evidence`，用于导出已有的真实位置与恢复事件；不修改算子或输入。主请求固定为 4608 个 token id，实际 tokenizer 与服务端计数、阈值证据见特殊窗口审查。

此前 B8 因宿主只配置一份金丝雀而在 attach 被两 rank 拒绝，原件保留。本次修复仅涉及宿主和 bootstrap：内部八条金丝雀逐条发送并等待完成，真实 token 组按内容和顺序核对两 rank，再传给既有 Worker 门禁；业务八题仍一次提交。B8 必须通过修复后的正式入口实测才能发布，详见 batch-routing-fix.md 和 special-profiles-evidence.json。用户 dcat 命令不变。


负责人最新口径：截图只用 manual/ 中标准 JSON curl；不要调用仍使用 text/plain 的自动演练 demo.sh 作为截图流程。详见 r2-use-constraints.md、r2-report-boundaries.md。产品代码及已运行原件保持不变。
