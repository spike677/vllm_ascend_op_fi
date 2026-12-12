# 黄区 .87 预检

12 月 12 日现场记录已核实。两份实例均为 TP8、DP1、EP8、V1 runner。首测先 V4，后 V4.1。旧版提交 567f6f11f 的官方示例 DP4 × TP4 不能用于此现场，入口已停用。

| 现场项 | V4 | V4.1 |
|---|---|---|
| 镜像 | v0.30.0-a3-lmcache-plus，CANN 9.2.1 | v0.32.0rc1-a3 |
| 原脚本 | v4-readonly/run_server.sh | start_dsv41_w4a8_nolmc_8card.sh |
| 模型 | 0731 W8A8 dynamic，4096 / 1 | 1017 W4A8，32768 / 16，Engram CPU offload |
| 预检差异 | 先去掉旧只读扩展，其余参数原样 | eager、同步、禁前缀缓存、去掉图配置中的 FULL_DECODE_ONLY 和 DSpark spec5 |
| 工具轮 | 仅替换原扩展 | 同样使用 V1，加入工具扩展 |

先做裸服务，再做工具验证。在独立测试实例取证，当前服务不执行。官方 [V4 教程](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/DeepSeek-V4-Flash.html)与 [V4.1 教程](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)仅供差异对照。V4 官方 post2 的取证不能代替 lmcache-plus。V4.1 镜像中 vllm/engine/arg_utils.py 第 380、1774 行支持 --no-async-scheduling。
