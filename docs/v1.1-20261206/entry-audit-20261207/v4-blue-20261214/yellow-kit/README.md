# .87 双卡预演后的八卡开发验证

只在专用、网络隔离、没有业务流量的临时容器执行。验证扩展用候选 wheel 的变换核对调用，未授予生产准入。先选与负责人交付的标签对应的模型；每个标签只验证同名模型。完整日志保留现场，只回传 FORMAT 到 EVIDENCE_SHA256 的文本。

## 取件

从负责人消息独立取得 TAG、COMMIT（完整 40 位 SHA）。在宿主执行以下两行。Git 应直接拉到四个 wheel。

```bash
git clone --depth=1 --branch "$TAG" https://github.com/spike677/vllm_ascend_op_fi.git trial && cd trial && test "$(git rev-parse HEAD)" = "$COMMIT" || exit 1
cd docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/yellow-kit && sha256sum -c SHA256SUMS || exit 1
```

## 现场准备

保留 .87 现场驱动、固件及挂载。每阶段用全新容器，专用卡 0–7，离线阶段不用卡。将当前目录只读挂到 /kit，证据目录挂到 /out，各阶段共用同一份证据目录，首次必须为空。模型只读同路径，配置、量化描述及权重索引必查。完整逐文件哈希可在三个命令末尾统一加 --full。不要并行启动两个阶段。无 KV connector，无其他扩展。开发 RPC 只监听容器回环，不对外发布端口。

| 标签 | M | 官方镜像 quay.io/ascend/vllm-ascend | 模型和端口 |
|---|---|---|---|
| yellow-kit-v4-r2 | v4 | v0.30.0-a3 | /AIdata/JW/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8，19350，网卡 enp196s0f0 |
| yellow-kit-v41-r2 | v41 | v0.32.0rc1-a3 | /AIdata/JW/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8，8020，Engram CPU offload |

容器启动时传入 M 和 IMAGE_ID 环境变量。IMAGE_ID 从宿主实际镜像 `docker image inspect --format '{{.Id}}' "$IMAGE"` 取得。阶段脚本按模型核对该值。禁用优化模式，使用镜像自带 Python。确认每次都是独立容器和新进程，上一轮服务已退出，端口和卡空闲。

## 三阶段顺序

1. 离线检查约 2–5 分钟。应有 METADATA 和 WHEELS 通过，CPU 24 项。

```bash
cd /kit && sha256sum --quiet -c SHA256SUMS && python -B stage.py "$M" offline /out
```

2. 裸服务约 10–40 分钟。预期 BASE 有 4 个 token。无控制扩展的阶段，Worker 一律标 NOT_OBSERVED。

```bash
cd /kit && sha256sum --quiet -c SHA256SUMS && python -B stage.py "$M" plain /out
```

3. 扩展约 15–55 分钟。预期 BASE、LOGITS 和 TP 通过，8 行状态 PASS。按各行核对词表区间、每 rank 一个 KV head、专家区间、TP 和 EP 成员。检查故障前后及恢复 token。TP 的输出不变也要如实记录。三轮时长仅为估计。

```bash
cd /kit && sha256sum --quiet -c SHA256SUMS && python -B stage.py "$M" tools /out
```

任一失败停在该阶段。暂停后遇到状态不明或缺 rank 不恢复调度。专用服务由脚本终止，确认容器内无残留进程；需要重试时另建证据目录，保留旧目录。不要手工恢复其他控制器的暂停。SHA256 对应阶段目录中 SHA256SUMS.json 的原字节，清单不含自身。文本校验可发现损坏，不能替代原件审计。蓝区用 `python -B receipt.py 回传.txt` 导入，REVIEW_REQUIRED 等待人工确认，不自动登记。

黄区只确认三类事实。第一，A3 上 TP 入口与 MoE 通信融合的实际路由。第二，八个真实 Worker 的身份、切分数字、排空和恢复。第三，真实权重加载及生成效果。无须重做蓝区的脚本负例。
