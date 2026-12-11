# 环境取证准备

截至 2026-12-11 的只读核查。没有拉取新镜像，没有删除镜像/提取物。

## 官方版本与 tag

官方最新正式版为 `v0.30.0.post2`；`v0.34.0rc1` 是预发布。官方列表还列出 `v0.32.0rc1`、`v0.30.0`、`v0.30.0rc1`、`v0.27.1rc1`；中间版本需按发行清单核实，不能按数字补齐。[官方发行列表](https://github.com/vllm-project/vllm-ascend/releases)

|版本|A2 Ubuntu tag|A3 Ubuntu tag|当前状态|
|---|---|---|---|
|0.26 RC|`v0.26.0rc1`|`v0.26.0rc1-a3`|官方命名已核实；尚未解析待拉取 digest|
|最新正式|`v0.30.0.post2`|`v0.30.0.post2-a3`|官方命名已核实；尚未解析待拉取 digest|

镜像仓库均为 `quay.io/ascend/vllm-ascend`。Ubuntu/openEuler 后缀不可混用；实际黄区镜像若有 middleware 或现场修改，应保留差异包，不能用官方同版本源码假装完全一致。[0.26 安装表](https://docs.vllm.ai/projects/ascend/en/v0.26.0rc/installation.html)；[当前正式版安装说明](https://docs.vllm.ai/projects/ascend/en/v0.30.0/getting_started/installation.html)

## 黄区身份缺件单

分别为 .86（910B3）和 .87（A3）的**当前目标实例**提供一份文字/JSON 身份：

- 镜像完整仓库名、RepoDigest、image ID、CPU 架构；若没有 RepoDigest，说明镜像来源及构建清单。
- 实际 `vllm`、`vllm-ascend`、`torch`、`torch_npu`、transformers 版本，以及框架/插件现场改动文件 SHA。
- CANN/toolkit/ops 版本和挂载路径；驱动、固件、硬件产品型号、卡数和互联拓扑。
- 模型配置与量化制品清单 SHA，TP/EP/PP/DP/CP、eager、prefix/MTP、Worker 扩展及插件入口。
- 该实例是否为可试注入测试实例；恢复默认仅状态重置，重启需要单独运维决定。

不要求提供凭据或模型权重。历史 .86/.87 文字只作线索，以上身份未齐之前不猜测当前 digest。未向黄区发送消息，留给负责人转交。

## Platform 静态事实

已对本地新镜像源码做 AST 提取，见 `platform-source-facts.json`：A2/A3 → BaseDeviceAdaptor；310P → Ascend310PDeviceAdaptor；A5 → A5DeviceAdaptor。文件保留源码 SHA、方法、调用及条件分支，尚未把 S0 事实标为目标硬件实际选择。

重点影响：量化/矩阵乘、Norm/激活、RoPE、KV 布局与分页写入、MoE dispatch/combine、通信、采样。相同适配器类也可能因 capabilities、dtype、shape、模型配置走不同算子，必须比较方法中的条件与目标环境实际值。

## 磁盘

`docker-inventory.json` 记录 DockerRootDir=/home/docker-system，09:55 UTC 可用 108389269504 字节。只是一刻的快照，下载前重新查询。当前优先实机窗口，不满足“没有运行或即将启动窗口”的下载条件。

## 官方 registry 元数据核验

四个 tag 的 ARM64 manifest digest 已直接核验，详见 `official-image-metadata-20261211.json`。0.26 A2 的 digest 和 image ID 与 124 现有镜像完全一致，可复用现有镜像，无需重拉；0.26 A3 和 0.30 post2 A2/A3 尚未下载。此检查只下载 manifest/config，未下载镜像层。压缩层分别约 6.72/6.71/8.82/8.81 GB，不能当作解压所需空间；实际 pull 前仍检查解压、提取物、10 GiB 窗口预留和 5 GiB 余量。
