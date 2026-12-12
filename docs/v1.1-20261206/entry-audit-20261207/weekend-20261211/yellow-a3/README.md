# .87 独立实例预检

按 12 月 12 日部署记录和负责人对 V4 镜像的更正，先 V4，后 V4.1。均用单机 TP8、DP1、EP8、V1。脚本按记录中的参数重建，未拿到原脚本字节。停用旧 DP4 方案。

| 项目 | V4 | V4.1 |
|---|---|---|
| 官方 quay.io/ascend/vllm-ascend | v0.30.0-a3 | v0.32.0rc1-a3 |
| 参数来源 | v4-readonly/run_server.sh | start_dsv41_w4a8_nolmc_8card.sh |
| 模型与上限 | 0731 W8A8，4096 / 1 | 1017 W4A8，32768 / 16 |
| 验证差异 | 去掉旧只读扩展，沿用同步 eager 和禁前缀缓存，CANN 路径随官方镜像初始化 | 启用 eager、同步、禁前缀缓存，去掉 FULL_DECODE_ONLY 和 DSpark spec5，保留 Engram CPU offload |
| 端口 | 19350 | 8020 |

在隔离的官方容器内运行，模型只读挂回表内脚本指定的路径。V4 确认 enp196s0f0 存在。仅回环地址，勿对外发布开发接口。记录镜像 digest、驱动、固件、实际 CANN、插件和 8 卡映射。使用空闲端口并核验监听进程。每次取证用新目录。

```bash
family=v4  # 下一组用 v41
bash "start-$family.sh" plain
# 同一容器的第二个终端
python check-plain.py v4 evidence/v4-plain
```

核对健康、模型、推理原文及 SHA。完整停止本次裸服务，确认进程和监听退出。工具轮安装审查过的候选后执行，V4.1 的两处 v4 和输出目录同步换为 v41。

```bash
bash start-v4.sh tools
# 第二个终端
python check-plain.py v4 evidence/v4-tools
```

工具轮使用 b3_serve 提供控制入口，验证 8 个独立 rank 的组成员、V1 契约、控制和恢复后再试机制。缺任一 rank、状态不明或首轮推理失败，保存两次启动日志和原件，停止本项。预检只证明裸服务和扩展轮能推理。禁止把 124 的 TP2 结果写成 .87 的 TP8 验收。
