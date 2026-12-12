# 黄区 A3 单机启动预检

先跑 V4.1，再跑 V4。负责人协调独立测试机。只运行裸服务和一条纯文本请求。此步骤不装扩展、不加载故障工具、不登记。未通过前不要进入故障测试。两个脚本已在蓝区校验 Bash 语法和展开参数，尚无黄区启动、内存和推理结论。

| 项目 | [V4.1-Flash 官方 A3 单机配置](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html) | [V4-Flash 官方 A3 单机配置](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/DeepSeek-V4-Flash.html) | 预检选择 |
|---|---|---|---|
| 镜像和模型 | v0.32.0rc1-a3，1017 W4A8，Runner V2 | v0.30.0.post2-a3，0731 W8A8，采用 0.30 教程 | 严格分开，V4 采用已取证 post2 补丁版 |
| 拓扑 | DP4 × TP4，EP | DP4 × TP4，EP | 全部 16 个逻辑设备，保留 EP。仅验证单 TP 组无法证明全部 Worker 受控 |
| 图 | FULL_DECODE_ONLY、NPU Graph EX | 同左 | 显式 eager，删除图捕获配置，关闭 Graph EX。图内调用不在注入范围 |
| 投机 | DSpark，5 个草稿 token | DSpark，7 个草稿 token | 移除整项，避免将草稿行当作用户输出。V4 草稿内的 eager 选项不能代替主模型的 eager |
| 调度 | 显式异步 | 官方示例未指定，框架按环境决定 | 两者显式 --no-async-scheduling，便于核对每步和采样帧 |
| 状态 | Engram INT8 主机卸载及 DP 共享，单机禁用 SWA bounded replay | INT8 indexer，DSA CP | 保留官方设置。Engram 共享内存的所有权和重置需另证 |
| 资源 | 150000 上下文、8192 批 token、32 序列、块 128 | 1048576 上下文、10240 批 token、64 序列、块 32 | 保留原预算，记录启动内存和 OOM；服务默认只监听回环 |

同步开关按实包源码确认。0.32 的 vllm/engine/arg_utils.py 第 380、1774 行和 0.30 post2 第 361、1644 行使用 BooleanOptionalAction。vllm/config/vllm.py 分别在 1585 和 1438 行只对未指定值自动选择。vllm_ascend/platform.py 在无图分支关闭 Graph EX。V4.1 保留 IPC 共享、CPU 绑核、MC2 和共享专家 DP，权重和模型代码只读挂载。脚本不替换任何当前服务。图模式、投机解码或未获授权的现役实例不做试注入。

## 取件与运行

在 A3 主机按官方教程创建专用容器，host IPC，16 个逻辑设备。按下列 arm64 digest 取镜像，记录 Docker inspect 的实际 Id 和 RepoDigests。将本目录只读挂到 /kit，checkpoint 只读挂到 /model，独立输出目录挂到 /out。使用空闲端口。先确认没有其他实例使用这些设备。

```bash
# V4.1
docker pull quay.io/ascend/vllm-ascend@sha256:ceeb43a7cc175e24e30d3c74e269b85e7efaf68b1ee55e5661db6e3e7d025517
# V4，另一个窗口
docker pull quay.io/ascend/vllm-ascend@sha256:a7ab08f1f7e8c668f7a373789ba5de4476d37f68f95b26724a18b6eff768ce37
```

在测试容器终端一前台启动。V4 的两个终端都把 v41 改为 v4。输出目录每轮新建。

```bash
set -o pipefail
export FAMILY=v41 MODEL_PATH=/model DEDICATED_TEST=1
mkdir "/out/$FAMILY" && bash /kit/start-plain.sh "$FAMILY" 2>&1 | tee "/out/$FAMILY/serve.log"
```

服务就绪后，在同一容器第二个终端运行。

```bash
export FAMILY=v41
npu-smi info > "/out/$FAMILY/npu.txt"
python /kit/check-plain.py "$FAMILY" "/out/$FAMILY/check"
```

核对启动日志里的实际 Runner、TP/DP/EP、无图、无投机、同步配置。保留两个 health、模型名、请求、非空生成结果、实际 token 数及 SHA。回传进程和 die 对应、HBM、主机内存和错误栈。普通推理通过只说明该配置能启动并返回文本。失败时停本实例，保留首错和原件，禁止切回图模式或投机以换取通过。预检完成后用前台 Ctrl+C 正常退出并复核设备。下一阶段须等跨引擎控制通过，测试实例允许按部署策略重建一次，现役服务默认最多原位重置。
