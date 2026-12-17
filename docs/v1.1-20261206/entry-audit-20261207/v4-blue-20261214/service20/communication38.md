# 第 38 行通信输入的量化误差

## 能复用什么

本项要验证每个参与秩独立地用该次 BF16 发送缓冲的 absMax/127 作为步长，就近取偶、限幅到 [-128,127]，再转回 BF16 送入真实 TP SUM。全零输入保留原始位并正常参加归约。要证明网络上以 INT8 传输，还需独立的传输证据。当前仅复核原件、接口和数值。未开放新变体。

| 原件 | 写入与消费 | 清理 | 复用边界 |
| --- | --- | --- | --- |
| q4-field18e-r1 | TP2，每秩各 1 次 [2327,2048]，变化 4,593,216 / 4,553,098。两秩各有量化、HcclAllReduce 入口、完成三条事件 | 调用方未改动，原生缓冲已释放，随后 audit 两秩空闲 | 旧包的本秩量化、参考吻合和通信事件。缺逐事件组与流的完整标识，不能据此认定新制品已接通 |
| v41-dspair-r3 | 两秩各 8 次，高层三值处理，各有 8 次 c10d 实参重叠和内容读证 | disarm 后未空闲，同一 boot、session、PID、分片的 clean 后空闲 | 小样三值处理与恢复。不能转用作 /127 或原生通信证据 |

[分秩重读](comm38-history.json)按原始包、行版本和回执正文 SHA 关联。用 [collective_history.py](../../../../../tools/service_validation/collective_history.py) 读取原有 blue18 两份 facts 文件，重核 TP 有序成员、序位、原始日志和释放。地址和物理调用序号只在各自进程的同一调用内比较。Qwen4 的事件保留进程号，但没有每条事件的 boot 字段。历史 C25 的固定库 379dd77f…、旧包 blue 接口 e8180591… 与 b3 接口 2d0480ef… 的来源或算法不同，禁止互换。V4.1 的三值记录只追到框架调用。

## 四套环境核查

| 模型 | 安装镜像 | CANN | HCCL 提供库 SHA 前缀 | A2 进程映射对照 |
| --- | --- | --- | --- | --- |
| Qwen4 | [A2](comm38-abi-q2.json) / [A3](comm38-abi-q3.json) | 9.3.0.P253 | 5e6358c99374 | [qvis42](qvis42-decode-mapped.json) |
| V4.1 | [A2](comm38-abi-v2.json) / [A3](comm38-abi-v3.json) | 9.2.1 | da6dd17ffd21 | [vvis42](vvis42-decode-mapped.json) |

四镜像分别以配置 ID 锁定，无设备、无网络。分别编译 HcclAllReduce 函数签名及 BFP16=11、SUM=0 静态断言。用动态库句柄查地址，再查 HcclAllReduce 和 aclrtSynchronizeStream 对应的实际提供文件、SHA 和可用 build-id。两组库都没有提供 build-id。A2 抽查两秩的 libtorch_npu、libascendcl 和 libhccl 映射均与各自独立检查相符。单独打开库和 Worker 映射都不能证明某一步业务调用了该符号。A3 未加载模型。

[纯计算编译检查](../../../../../tools/service_validation/collective_abi.py)只编译两个历史源文件各自的 TEST_ONLY 分支，拒绝带通信入口的测试库。源 SHA、g++ 命令、产物、完整输入和逐样本输出见脚本及各自记录。共 4 个镜像 × 2 个算法 × 5 组有限样本，40 组全部与 [Python 参考复算](comm38-replay.json)逐位一致，另核拒绝 NaN 和无穷大时输入未改。包括正负零、半步取偶和秩间幅度差异。反例中两个秩的峰值分别为 1 和 256，改用全组步长后，模拟求和的第 2、4 个 BF16 字从 16129、15489 变为零。实际传输库未在这个测试中构建或调用。

复算时使用 [collective_replay.py](../../../../../tools/service_validation/collective_replay.py)，参数依次为本目录与原 dev42 wheel 路径。检查 Python 参考文件与 wheel 同源、构建摘要和已安装源码身份，两类 SHA 分开核对。第一次离线工具曾将 wheel 文件 SHA 与已安装源码集 SHA 相比，触发 ARITHMETIC_WINDOW。已修正并重读原件，未重开设备窗口。

## 从模型定位实际通信

[源码身份](comm38-paths.json)按四个镜像分别列出。以下为候选调用，执行还需实参核对。

- Qwen4 的 qsa.py 在 A2 第 1405 行、A3 第 1402 行把门控结果交给 o_proj。检查 HC 序列并行、投影组选择及实际归约。常规行并行 linear.py 第 1887–1888 行在 reduce_results 开启且组宽大于 1 时求和。语言头的词表拼接不作 TP SUM 证据。
- V4.1 先选实见的 wo_b。dsa_v1.py 第 2569 行回写投影，常规 linear.py 第 1781 行可达 TP 求和。第 2554 行独立投影组随后走分散归约。按层和步骤核查 SP、OTP 及首次 hc_post 读取。小样证据不推断完整 TP8。
- 两者都可检查标准词表嵌入的 output_reduce_group。需真实跨秩归约和首层读取，Qwen4 第 449 行、V4.1 第 417 行。排除单秩旁路及仅发生 token 交换的步骤。
- V4.1 NPUCommunicator 继承基类归约。Qwen4 的 npu_communicator.py 第 170–173 行另有量化分派，历史固定两句 AST 无法识别回退。须逐调用核查实际对象与实参。INT8 路径可能按形状、类型、阈值回退到 BF16。实际量化分支先做 FP32 MAX，再按每通道全局峰值和 127 整除组宽的上界做 INT8 SUM。MXFP8 路径还可能是 AllToAll、局部求和再 AllGather。都不能套用本项变体。

## 开放前仍需补齐

原生实现须核准目标栈构建及依赖，排除固定 9.1.0 回退。按真实有序成员、组身份、代际、逻辑步骤、实际流、发送和接收范围核对，复查原值、私有操作数、接收结果及首个读者。全组必须遵循相同的调用顺序。旧实现对单个物理缓冲限制为 33,554,432 元素，且本地异常可能在真实通信前提前返回，不能直接启用。拒绝和回滚要能证明没有成员独自进入或跳过通信。尚缺目标制品的同组调用、完成与恢复证据，未作正式 dcat/CFE 或现场登记。
