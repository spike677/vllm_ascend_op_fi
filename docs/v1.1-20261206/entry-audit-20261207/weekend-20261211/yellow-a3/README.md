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
python check-plain.py "$family" "evidence/${family}-plain"
```

核对健康、模型、推理原文及 SHA。V4 请直接按 [专用验证单](V4.md) 使用 [验证包](v4-trial-r1.zip)，核对 [SHA256](v4-trial-r1.sha256) 后从裸服务开始。工具轮使用包内 start-extension-v4.sh 建立安装和模型身份，不单独调用 tools 模式。V4.1 先只验证裸服务，回传确认后再交验证包。所有结果均待 .87 独立验证。
