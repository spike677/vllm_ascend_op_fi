# kit-a6 只读启动说明

kit-a6 不包含注入 Runtime、故障 handler、许可安装或 clean 接口。只读普查展示观测覆盖；原始 JSON 保留历史字段便于核对，但其中的未绑定状态不是兼容性结论。

## 准备身份与命令

在专用容器启动前，宿主保存本次实际镜像的 `docker image inspect` 原始 JSON，例如 `docker image inspect <已确认的镜像ID> > image-inspect.json`。将该文件只读映射到测试容器。不要填一个推测的 tag 代替镜像 ID。

在容器内生成完整模型清单，输出必须在模型目录之外：

```bash
python "$KIT/readonly_launch_identity.py" --model-dir "$MODEL" --output "$EVIDENCE/model-manifest.json"
python "$KIT/check.py"
python "$KIT/prepare-launch.py" \
  --kit "$KIT" --original-argv "$EVIDENCE/original-argv.json" \
  --members '[0,1]' --port 19374 \
  --image-inspect "$EVIDENCE/image-inspect.json" \
  --model-manifest "$EVIDENCE/model-manifest.json" \
  --output "$EVIDENCE/readonly-launch.json"
```

`original-argv.json` 是正常服务的参数数组，不能是 shell 命令文本。模型、TP、eager、量化、长度、并发、prefill 配置都保留，只更换专用监听地址、端口和扩展。清单覆盖模型目录中的配置、索引及全部权重等文件；不改、不移动模型文件。大模型初次哈希需要时间，使用实际记录的耗时。

启动器输出完整 `env ... python -P ...` 命令。命令中自动传递 kit 绝对路径到 `PYTHONPATH`，并保留已有的 CANN Python 路径，子 Worker 能继承；镜像 ID 和模型清单 SHA 同时传入环境记录。复制输出的整条命令执行，不只复制尾部 python 部分。

## 卡号与 rank

宿主只映射物理卡 4/5 时，容器内设备可能重新编号为 0/1。先在容器检查实际可见设备，使用容器内编号配置 `ASCEND_RT_VISIBLE_DEVICES`；不要再把宿主编号 4/5 当作容器内编号。`--members` 是实际 TP 全局成员，不是物理卡号，必须与运行时匹配。

## 回传

分别保存元数据、带请求的采集和撤下观测器后的恢复结果。`collect.py` 的人读/状态摘要显示模块、完整 schema 和执行帧的观测覆盖；逐契约的“一致/有差异/未走到”由离线评估工具结合 A2 参照出具。它们都不会授予开启权限或 L3。

保存镜像检查原件、模型清单、启动 JSON、服务日志、采集事件页与 SHA 清单。若身份字段缺失，不使用 null 填充继续启动。只读评估中看到数值消费者不等于完成故障后的恢复证明。

## V1 新增范围（2026-12-09）

宿主按实际安装的 vLLM 版本显式选入口：保留 0.26/0.30，0.32 仅只读入口；Qwen4 固定开发版 0.1.dev1+g65ada0c40.empty 使用 common.cli_args/common.startup 和 launchers.api_server.entry。未知版本或依赖导入失败不回退。

V2 在本次 prepare_inputs 返回后记录真实 InputBatch，并以 req_states.req_id_to_index 核对状态槽位。batch 行号与状态槽位分别保存，sample_tokens 清空 execute_model_state 前保存 CPU 元数据。只允许原生 dataclass slot 和已存字段，不调用属性 getter。普通无 draft 的 token 范围必须同时满足 num_scheduled_tokens、query_start_loc_np 和 num_tokens；其他情况明确 UNKNOWN，不声称 MoE/padding 行归属。

V1 无设备通过只证明入口、独立导入与 CPU 构造的协议用例，不证明真实采集、KV 释放顺序、数值确定性或故障适用性。上述现场事实由 V2 新窗口获得。此 kit 没有完整 logits 数值采集或注入接口；完整 logits 对照由 V2 单独的只读观测工具负责。蓝区物理卡为2/5，现场按可见设备编号启动，不能照搬黄区4/5。
