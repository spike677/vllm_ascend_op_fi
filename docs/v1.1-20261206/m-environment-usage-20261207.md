# M 环境兼容使用说明（开发候选）

当前候选是独立 M 开发包；rc1 产品和截图基线不变。M1–M3 的 M04 候选已通过 A2 的 8 正例及 1 负例；M05 加入 M4 接线，325 项无设备检查及 M06 的 15 正例＋1 负例通过。本文不表示已经正式发布或登记资格。M7、M8 等待黄区 Y1 规则原文；这里的命令经过产品 registry 入口，不宣称已经验证正式 dcat ELF 的占位符规则。

## 启动与预检

先离线安装候选，清除指向源码树的 PYTHONPATH，使用安装目录导入。启动前的 rc1_identity.py 对安装模块和只读模型制品生成 installed-identity.json；文件内包含逐文件 SHA、软件版本、模型制品清单摘要。环境标识使用实际镜像 digest 或 config ID，不用浮动 tag。启动服务前设置：

```sh
export DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json
export DCAT_ENVIRONMENT_IDENTITY_SHA256="$(sha256sum /evidence/installed-identity.json | cut -d' ' -f1)"
export DCAT_IMAGE_DIGEST=sha256:<实际镜像身份>
export DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json
export DCAT_B3_VALIDATION_SHA256="$(sha256sum /evidence/validation.json | cut -d' ' -f1)"
```

`m_preflight.py` 使用已安装模块检查这些文件，不连接 Worker、不安装许可、不发送推理请求：

```sh
python -I /tools/m_preflight.py \
  --identity "$DCAT_ENVIRONMENT_IDENTITY" \
  --identity-sha256 "$DCAT_ENVIRONMENT_IDENTITY_SHA256" \
  --image-digest "$DCAT_IMAGE_DIGEST" \
  --validation "$DCAT_B3_VALIDATION_CONFIG" \
  --validation-sha256 "$DCAT_B3_VALIDATION_SHA256" \
  --output /evidence/environment-preflight.json
```

预检成功只说明文件和安装身份自洽。实际目标绑定、算子和 rank 组仍由 Worker 逐能力探测。更换模型权重、镜像或产品后，重新生成身份回执和探测；不要复制旧的已验证状态。

## 按状态选择能力

|list/show 状态|含义与操作|
|---|---|
|validated|该精确环境组合有已审查实测证据；仍要通过本次 inject 验证。|
|available_unvalidated|静态和运行结构探测通过，可以开启；回显保留“环境未验证”。|
|unavailable|当前组合明确不满足该能力条件；按具体原因选择其他能力或调整部署。|
|unknown|必需的源码契约、绑定或身份信息不完整；先补齐，不直接开启。|

当前 M 开发候选没有预填 validated 资格。65 个公开名仍逐项显示，视觉合并名保留内部配方元数据。四个能力依赖自建原生故障库：projection.input_buffer_swap、attention.destination_misdirect、kv.tail_corruption 使用 postwrite；comm.allreduce_quant.native 使用 HCCL 拦截库。其他能力也受模型结构、vLLM/vLLM-Ascend 路径和 torch/torch_npu 算子约束；INT8 权重物理恢复还直接调用 CANN 的 aclrtMemcpy。“不编译自建库”不表示通用。逐配方审计见 [入口审计](entry-audit-20261207/audit-findings.md)，该审计为静态设计结果，不授予新环境资格。

## inject、query 与 clean

日常 inject 现在先执行该能力对应的有界基线请求，再开启并运行故障验证。验证只检查本次请求的命中、消费和输出摘要，不跑 NLL/PPL 套题。业务请求在控制期间排队，验证成功后继续服务。返回成功时故障仍开启；输出没有变化也会如实记录，不能把回答变化当成消费证明。

启动请求清单的 schema 为 `dcat.inject-validation.v1`，包含 `profiles` 和内部配方到 profile 的 `recipes` 映射。文本、B8、8K、视觉、通信分别配置；B8 是 8 条输入，8K 是 4097–8184 个明确 token，视觉带真实图像。各阶段最多 120 秒、生成 1/4/8 token、非流式；不能用一条文本 prompt 证明视觉点已执行。A2 的文本请求走视觉目标是故意构造的零命中负例，不是推荐配置。

使用 `dcatpfi-b3-registry list`、`show <公开名>` 查看状态，`enable <公开名>` 开启，`status <公开名>` 查看，`disable <公开名>` 清理。dcat 用户动词仍为 inject/query/clean，由前端转成 registry 动词；不能把 dcat 动词直接传给 registry。命令参数不加入验证请求，验证请求由启动清单固定。原件由 JSON_FILE 指向，终端最后一行显示“详情”。

|结果|服务状态与处理|
|---|---|
|exit 0|本次命中和消费已证实，故障开启；完成业务后 clean。|
|exit 4，未改动状态|开启前拒绝，服务可继续；按原因补配置。|
|exit 4，已恢复|验证失败，标准 clean、完整输出恢复和全 rank 审计均有证明；本次仍算失败，可修正请求清单后重启再试。|
|exit 5，recovery_required|无法证明恢复，readiness 不可用且新业务被拒；保留 JSON/Worker 日志并重启专用实例。不会恢复其他控制器发起的暂停。|

## Native 与第二环境

M5 的 CANN 9.2.1 开发组合包带两个库、构建记录、依赖路径及 SHA、ELF/符号检查和全部包文件校验。标准 A3 镜像的无设备加载成功不能替代黄区自定义镜像实测。四个 Native 依赖项须在现场证明实际消费、clean、完整恢复和全 rank 审计；不直接替换 rc1 的库。

0.30 的 norm、PreparedLinearInput、decoder 和多模态 RoPE 已接入审定分支，PCP 与 SP 的行归属缺口保持 unknown。具体范围见 m4-runtime-review-20261207.md，现场步骤见 m4-yellow-030-observation-and-acceptance.md；CPU 和 A2 0.26 回归不能替代 0.30 实测。
