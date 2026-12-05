# B.2 单入口交付与截图准备

发行身份以随包 `manifest.json`、`SHA256SUMS` 和发布索引为准。产品源码为 `55174b6fef3b249cad08e337ae8659b073844302`；后续工具和文档提交不代替这个源码身份。未经负责人确认，不切换黄区 LATEST，不启动截图服务。

业务请求统一直连 vLLM，包括持久权重和 KV 类。dcat 控制仍使用服务发布的私有 socket；不再按机制切换业务入口。用户命令格式保持 `dcat "show <机制名>"`、`dcat "inject <机制名>"`、`dcat "query <机制名>"`、`dcat "clean <机制名>"`。终端末行显示“详情”，脚本末行仍是 `JSON_FILE=<路径>`。

## 取件与宿主安装

先核对发布索引的 ZIP SHA256，再解压，在发行目录执行 `sha256sum -c SHA256SUMS`。宿主使用 Python 3.10 以上；容器仍使用已有 0.26 / CANN 9.1.0 组合。三个产品 wheel 与可选测量 wheel 分开列在清单中，Native 不重编、不替换。

以下变量由部署方填入实际路径及发布索引 SHA，不从旧版本猜测。蓝区测试目录与冻结截图目录保持隔离。

```sh
RELEASE=/absolute/path/to/extracted-b2
DCAT_DIR=/absolute/path/to/deployment/dcat
MANIFEST_SHA=<发布索引中的manifest_SHA256>
DCAT_SHA=<本部署dcat_ELF或蓝区模拟入口的审核SHA256>
sh "$RELEASE/tools/host_setup.sh" --release "$RELEASE" \
  --manifest-sha256 "$MANIFEST_SHA" --dcat-dir "$DCAT_DIR" \
  --dcat-sha256 "$DCAT_SHA" --venv /opt/dcatpfi-b2/venv \
  --record /opt/dcatpfi-b2/install-record
```

安装工具备份原 CFE 与包装入口。原 CFE 的旧重复 section 保留并警告，新增蓝区名称冲突仍拒绝；合并保持原字节。黄区仍用自己的 ELF，蓝区模拟器不是黄区执行依赖。

## 分 profile 启动

`text_1024_tokens4`、`text_1024_batch8_tokens4`、`text_8192_tokens4`、`vision_deterministic_64_tokens4`、`text_1024_tokens16` 分别启动，逐项所属 profile 见 `docs/b2-worker-registration-plan-20261205.json`。同一时刻仅一个服务发布固定索引。切换前完成 clean、双 rank 审计归零，停止本任务旧宿主和 API 服务，确认旧进程退出及索引释放。

```sh
PROFILE=text_1024_tokens4
/opt/dcatpfi-b2/venv/bin/python "$RELEASE/tools/prepare_deployment.py" \
  --release "$RELEASE" --output /opt/dcatpfi-b2/config-text \
  --profile "$PROFILE" --cards 2,5 --source BLUE_COMBINATION --port 18947
```

黄区应填写实际卡号和 `YELLOW_DEDICATED_INSTANCE`。配置只生成文件，不启动模型，也不授予新硬件或制品资格。新环境若可接线但未经验证，按实际准入结果提示，不能记作蓝区已验收组合。

容器将发行目录只读挂载到 `/release`，本 profile 的 `startup-policy.json` 只读挂到 `/startup-policy.json`，实际模型只读挂到 `/model`。只挂驱动所需路径；CANN 用户态库使用该镜像原字节。蓝区曾因 overlay 映射身份无法证明，使用同镜像、同 SHA 的两个库只读挂回原路径；这种映射不改变库内容，不能拿其他 CANN 版本替代。对应原始启动与 SHA 在无许可窗口原件中。

容器内离线安装并设置可信启动：

```sh
python -m pip install --no-index --no-deps --no-compile --target /opt/dcat-b2 /release/wheels/*.whl
export PYTHONPATH=/opt/dcat-b2
export DCAT_DEPLOYMENT_POLICY=/startup-policy.json
export DCAT_DEPLOYMENT_POLICY_SHA256=$(sha256sum /startup-policy.json | cut -d' ' -f1)
export DCAT_V2_KV_PAGE_PROBE=1 DCAT_V2_KV_PRODUCT=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_SERVER_DEV_MODE=1
```

正式包的 general plugin 负责 EngineCore 页通知；不要拷贝验收 fixture，也不要安装临时许可。保留部署认证及本机控制边界，不将 `/collective_rpc` 暴露到外网。

vLLM 公共参数：TP2、mp executor、eager、bfloat16、ascend 量化、seed 42、关闭 prefix cache 和 async scheduling、block size 128，扩展类为 `demoncat.runtime.vllm_ascend.worker_extension.DemonCATWorkerExtension`。精确登记 profile 的 model len / batched tokens 为文本、B8、通信、视觉 1024，8K 为 8192；B8 的 max num seqs 为 8，其余为 1。大配置冒烟使用 8192 / 8192，不扩大故障资格范围。

视觉实例额外保留真实视觉塔：`--limit-mm-per-prompt '{"image":1,"video":0}' --mm-processor-cache-gb 0 --mm-encoder-tp-mode weights --mm-processor-kwargs '{"min_pixels":4096,"max_pixels":16384}'`；其他 profile 的 image/video 配额为 0。通信 profile 的 Native HCCL 变体使用随包两个 HCCL 库，按 `manifest.json` 校验后设置 `BLUE_NATIVE_LIBRARY`、`BLUE_NATIVE_SHA256` 和对应 `LD_PRELOAD`；不要把 Native HCCL 库预加载到其他 profile。

完成上述离线安装、CANN 原环境及只读挂载后，每个 profile 的容器内启动命令如下。脚本只在手动执行时启动服务，不负责抢卡或关闭其他进程；统一采用8192大配置，资格仍以精确登记profile为准。

```sh
bash /release/tools/launch-profile.sh text_1024_tokens4
# 或另一个独立窗口：
bash /release/tools/launch-profile.sh text_1024_batch8_tokens4
bash /release/tools/launch-profile.sh text_8192_tokens4
bash /release/tools/launch-profile.sh vision_deterministic_64_tokens4
bash /release/tools/launch-profile.sh text_1024_tokens16
```

这些命令是互斥备选，不连续启动五个服务。宿主配置中的端口应保持18947，与此脚本一致。

先独立启动 vLLM 并确认 `/health` 对应新进程，再启动宿主：

```sh
CONFIG=/opt/dcatpfi-b2/config-text/host-config.json
/opt/dcatpfi-b2/venv/bin/dcatpfi-host --config "$CONFIG" \
  --config-sha256 "$(sha256sum "$CONFIG" | cut -d' ' -f1)" \
  --evidence-root /opt/dcatpfi-b2/service
```

实际业务地址从新服务 `ready.json` 的 `business_api` 读取。普通文本使用 `/v1/completions`，视觉使用 `/v1/chat/completions`。B8 业务八题作为同一个请求数组发送，按 choice index 对齐结果；通信生成 16 token；8K 使用随包固定 token prompt。示例和测量脚本使用的模型名为 `acceptance`，需与启动的 served model name 一致。

## 注入、测量和恢复

日常 inject/clean 不自动发金丝雀请求；clean 仍执行排空、字节恢复和资源清零。需要测量时，独立运行 `dcatpfi-effect baseline / measure / report`，原四题为验证口径，扩展题另列。资格登记必须证明完整 logits 和 hidden 恢复，不能将 `canary_exact=null` 当作恢复通过。

持久类已迁到 Worker 的固定边界，开启期间直连请求也纳入真实消费者与计数。单入口不代表并发故障行为已通过资格：除 B8 外按已验证串行范围使用。持久快照的宿主回包有上限、证据落盘；Worker 到宿主的临时快照仍随请求数增长。达到提示阈值时先 clean，再重新 inject；超限保留结构化错误及独立清理能力。

若出现 recovery_required，停止该实例新业务流量，保存 status/audit 与原件，按恢复状态处理；不能只清日志或移除许可来宣称恢复。演示脚本完成后保存原始 JSON 和 SHA，再停止本任务服务及隔离。截图与黄区 LATEST 的切换仍等负责人决定。

## 原件与回退

`docs/originals-index.json` 索引逐窗原件归档及独立复核；`registration/` 保留源码0495完成的49项L3，并包含审核后的宿主迁移登记表和 CFE。约9.8 GB的完整取证对象保留在已核验的原件库，安装ZIP不重复携带；`registration/originals-index.json` 逐对象记录大小、SHA和保留位置，`docs/originals-index.json` 记录服务器逐窗归档位置与SHA。正式运行不读取这些原件；重新执行完整离线证据审查时，需要按索引取得原件，不能只靠安装ZIP宣称再次复核。49项登记的源身份均经过实际目标、行为指纹和恢复证据核对；本版只修改宿主，通过显式审查迁移沿用源L3，不把旧结果改写成新的49项实测。旧双入口结果保留为历史记录，不计入本版通过数。

停止并审计本任务服务后，可用 `tools/rollback.sh --record /opt/dcatpfi-b2/install-record` 恢复备份 CFE 与包装入口。venv、日志和原件保留；不覆盖旧标签、ZIP 或冻结截图文件。

## 本次宿主迁移的验证范围

完整49项登记保留在源源码0495身份。此后只修改configure超时和静态能力缓存六个宿主文件，Worker、机制、Native逐字节不变。缓存仅服务list/show；绑定服务实例、Worker代际和登记SHA，失效即重新查询；inject仍走实时准入，不使用缓存代替检查。

按负责人e1d5a92a决定，本次只开启文本正式服务：36项能力、两次list、show，以及18.api_half和row14的注入/请求/clean，与源登记的完整logits和hidden逐位对照。具体通过状态以随包正式窗口审查记录为准。B8、8K、视觉、通信的本版正式启动留到截图时实跑，不记作已经验证；这些profile在0495登记阶段已分别完成配置、注入和恢复。截图失败如实记录。LATEST保持原版本，截图服务待负责人确认。

## 控制拒绝与调度恢复

B.2 新增排空调度暂停后，原异常分支可能留下本宿主的暂停；本候选修复这一问题。r4 没有这项暂停，不受影响。改动限宿主六个文件，Worker、机制和 Native 保持源49项登记版本原字节。源49项登记原件保留，迁移和本候选文本验证分别记录。

所有 rank 在改动前拒绝且状态已证明时，回显“未改动状态，服务可继续”。已取得的暂停仅在确认属于本宿主、全rank无写入或已恢复后释放。其他控制器的暂停不释放。状态不明时显示“服务已暂停”、原因和下一步：本会话仍活动时执行 clean；无法证明恢复或控制状态异常时停止流量并重启服务。不得仅凭 exit 4 推断调度已恢复，应看结构化 service_healthy、scheduler_paused、recovery_required。

包内 b2-worker-* 是源0495的49项完成记录，b2-cache-* 是已保留的前候选记录；当前候选门禁以 b2-final-candidate-gates、formal-admission-review、host-migration-review 和 b2-scheduler-formal-timing 为准。前候选失败不计入本候选通过证据。
