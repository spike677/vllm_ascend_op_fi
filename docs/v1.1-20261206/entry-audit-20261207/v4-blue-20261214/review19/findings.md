# Qwen4 A3 专用镜像核查结果

2026-12-15 · `yellow-kit-q4-r1` · [现场操作](README.md) · [41 行判定](rows41.md) · [逐行证据](rows41.json)

**可以继续用同一个 Qwen4 ZIP 做现场发现。** A2、A3 的原包无设备安装和四组入口检查通过。两镜像在无设备环境中直接加载框架 Native 扩展均退出 134。进入 A3 试验前先验证真实设备上的扩展加载和分派。A3 的注入、消费、恢复和资格均未确认。

|A3 初审|库行|现场次序|
|---|---|---|
|8 行软件入口可复用|12、15、16、17、19、23、32、39|核对词表投影、GDN 或真实视觉路径，授权后逐项试验|
|16 行需按现场分派确认|2、3、6、7、9、10、11、13、18、20、21、22、30、31、37、38|先核实独立量化、旋转、专家或通信路径，优化融合可能绕开选点|
|4 行需适配 QSA 快速路径|14、26、28、40|r1 有显式拒绝，快速路径开启时只收集事实，保留原优化配置|
|13 行未入包|1、4、5、8、24、25、27、29、33、34、35、36、41|原因保留在逐行表中|

## 核对的是哪一个构建

两次都用提交 `28aceeb432e361c96d50d9ad24fb59c8a98f5957` 的 [Qwen4 原包](../field18/q4-field18-f202cd51719e.zip)，SHA256 为 `f202cd51719e9a820049c6aa2aa7f071c514b11ccd3e7c7d2ff75a8b90a67d15`。原包记录的构建来源仍为 A2。两份回执用 `actual_image_id` 单独记录实际运行检查的镜像。

|核对项|[A2 原件索引](a2-check.json)|[A3 原件索引](a3-check.json)|
|---|---|---|
|[官方标签](https://docs.vllm.ai/projects/ascend/en/main/tutorials/models/Qwen4-35B-A3B.html)|`qwen4-35b-a3b`|`qwen4-35b-a3b-a3`|
|ARM64 配置 ID 前缀|`0e8b443d`|`c2e4c4ea`|
|vLLM 包元数据|`0.1.dev1+g65ada0c40.empty`|同左|
|vLLM-Ascend 包元数据|`0.1.dev7496+g1557e5b95`|`0.1.dev7495+gcd01a021e`|
|CANN / torch_npu|`9.3.0.P253` / `2.10.0.post7`|同左|
|本地逐文件校验数|29,447|29,597|

完整镜像索引、ARM64 子清单和配置 ID 见[分环境配置](qwen4-profiles.json)。[镜像清单](image-q4-a3.json)中 17 个压缩层有 16 个不同。首次整镜像获取中止后，[按层归档](acquisition.json)完成 271 段校验，核对全部 17 层的 SHA、配置和导入后的 RootFS。离线导入的临时标签没有 RepoDigest。[收尾记录](closeout.json)确认本地校验后已移除 124 上本次临时标签和两处临时目录，未清理其他镜像。现场需填实际镜像 ID、架构、可用的 RepoDigests 与实际启动引用，保留定制插件及有效配置差异。

## 安装、签名和库

- 无设备容器未挂载 NPU，禁用网络，驱动库只读。用原 ZIP 中的 4 个 wheel 离线安装，核对 735 个 Python 文件、8 个模块导入、4 组入口及 28 行清单。文本 23 行，B8 1 行，视觉 3 行，HCCL 1 行。检查使用原开发参数，未加载模型。
- [源码与符号差异](image-diff.json)中 vLLM 4,352 个文件、torch_npu 2,468 个文件、CANN 6,201 个头文件相同。25 个 torch NPU 算子名的调查结果一致。其中 24 个有注册签名，两侧都未查到 `npu_scatter_update_`，另一个名称 `npu_scatter_nd_update_` 有签名，不能混用。
- [14 个抽查头文件](signatures.json)的 27 个接口声明一致，均在 libopapi 或 libhccl 的导出表中找到。A2、A3 的 HCCL 库 SHA256 为 `5e6358c993749f9cc0a2c7fd28ec13d842a2603d3a0746dd59fd54abc08b580f`。原包 `libblue_hccl_quant.so` 依赖齐全，10 个符号均解析，HcclAllReduce 只做 dlsym。没有发现需要重编交付库的 ABI 差异。第 38 行仍需证明实际加载、通信成员、顺序和调用。
- 15 个库路径中 12 个字节一致。A3 额外有 `libengram_host_vmm.so`。框架的 `vllm_ascend_C` 多 4 个导出，`libvllm_ascend_kernels.so` 的设备对象从 ascend910b1 换成 ascend910_9391。保留各镜像自带版本，禁止跨硬件替换。
- [A2](operators-a2.json) 和 [A3](operators-a3.json) 额外导入 5 个框架模块。融合门控注册签名、Python 参数和基于镜像 PYTHONPATH 的 GBSA 回退导入结果一致。后者只暴露可变参数，详见 [A2](cann-env-a2.json) 和 [A3](cann-env-a3.json)。`signatures.json` 的 `probes_equal` 包括二进制摘要，所以两份完整探针记录有差异。

## 未通过的补充检查

[A2 分库加载](extension-a2.json) 和 [A3 分库加载](extension-a3.json) 在五个 CANN 依赖打开后，加载 `libvllm_ascend_kernels.so` 均退出 134。按框架导入顺序复核时，[A2 直接加载](direct-a2.json) 和 [A3 直接加载](direct-a3.json) 都在导入 `vllm_ascend_C` 时出现 `std::logic_error: basic_string::_S_construct null not valid`。尚未到达 meta 注册。没有证据能仅凭这个现象确定根因或归因于 A3 ABI。

现场先在同配置隔离副本确认 Worker 正常启动、真实设备上的扩展加载与算子注册，记录实际 GBSA 分支、原生 out 或回拷，以及后续读者。若仍失败，保留首错、库身份和受影响行，不替换库或强制关闭优化。普通发现只核查对象，无法代替实际调用验证。

在后续[第 10 行 A2 离线实测](../upgrade19/row10-q4-r3-device.json)中，日志第 277–279 行依次报告融合 RMSNorm 与 MRoPE、原生请求合批 LightningIndexerV2（页大小 32）和 CANN GBSA。该实例启用了 eager。证据限于 A2 实例日志，不能证明每个 rank 的底层函数调用，也不改变两个无设备扩展加载的结果。该窗口在后续八题恢复检查时出现一次差异，[首错另列](../upgrade19/row10-followup.md)。

## 影响哪些路径

- [函数和清单差异](dispatch-diff.json)显示 vLLM-Ascend 的 965 个 A2、969 个 A3 Python 文件中，961 个相同。A3 新增 4 个融合算子实现文件。共有文件里构建信息和版本号变化，另外两处是 `qsa.py` 和 `model_state.py`。
- A3 的 `qsa.py` 在第 596、1709、1719 行通过投影模块处理输入。A2 遇到已准备的量化输入会直接调用 `quant_method.apply`。两处压缩 Key 缓存后端选择在 A3 只按块大小和整除条件判断。第 6、14、22、28、40 行的 r1 清单固定了这个文件，现场若仅有此项差异，原包会进入可写的 L2 探索路径。第 26 行虽未固定此文件，仍会命中快速路径拒绝。清单匹配和运行分派须分别判断。
- 第 14、40 行需追踪 LightningIndexerV2 的 `source_row_map`、页槽、写入与 GBSA 读取。第 26 行查输出地址、回拷和残差。第 28 行查首有效因果键、分母贡献及融合门控的原址读取。eager 下仍可能融合。第 6、22 行分别核查 4096 边界与前一逻辑位置，不共用一次命中。
- `model_state.py` 改变 n-gram 上下文准备。现场保留原 PCP 与解码配置，核对有效位置、已计算 token 和填充。两个镜像内查到的硬件能力表相同，A3 配置比 A2 多 12 个能力标志，其中包括 QSA 快速路径、共享专家融合、MC2 和 RMSNorm 动态量化。实际执行分支须看 Worker。
- [CANN 设备算子元数据](cann-metadata.json)中，Transformer 组有 126 项相同，8 项有变，6 项只在 A2 对应清单出现，9 项只在 A3 对应清单出现。具体包括 MegaMoE、分发和合并、AllToAll 矩阵乘、ChunkGatedDeltaRule 的精度和同步选项。清单有无某项不足以断定运行时支持。第 15 行的 GDN 选点文件一致，仍需看实际读者和分片。
- [独立发现工具](../upgrade19/README.md)在 [Qwen4 A2](../upgrade19/inventory-q4-a2-1e5714717b9d.json)、[Qwen4 A3](../upgrade19/inventory-q4-a3-1e5714717b9d.json) 和 [V4.1 A3](../upgrade19/inventory-v41-a3-1e5714717b9d.json) 完成安装和参数解析。只读授权下使用该入口。三组分别保存现场数据，当前均未授予正式资格。
