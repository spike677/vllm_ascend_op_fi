# Qwen4 真实权重，边界核查

核查对象为 [冻结镜像及输入](dcat-blue-1214-q4-qfollow-r3-input.json)，配置 ID 为 `sha256:0e8b443dc96e2b6e66180ee657e735240356a9bbb64b6362644cfa2d599ea7e7`。镜像名相同的现场实例仍要核验 ID、实际设备、TP/EP 成员、制品及启动配置。

## 同提示零写入对照

[复算结果](q4-noise-check17.json) 和 [脚本](../../../../tools/weekend_lab/noise_check17.py) 取自同一进程同一提示的三次基线。每个位置分别取两两比较的最大排名 logprob 差和 top-5 文本集合 Jaccard 距离，分别乘以 1.5。四个位置中任何指标超界就标记该请求。14 次只观测请求均核验两个 rank 零写入，4 个生成 token 全部一致。第 6 行是另一条长提示，未参加计算。

以第一次基线为参照时，2、9、18、37、41 共 5 次超界，占 35.7%。第 2 行首位置最大排名差 0.893759，上界 0.778673。换用第二、三次基线，超界分别为 2、9 次。该结果只描述本组原件。没有完整 logits 和 hidden，也没有跨进程标定。恢复检查使用实际字节、状态、资源、审计以及新请求。此统计不参与门禁。

## 源码和运行证据

- 8。镜像内 `vllm/config/parallel.py` 默认 prefill_context_parallel_size 为 1。本次命令没有覆盖。实际 `vllm_ascend/models/qwen4_exp/qsa.py` SHA256 为 `41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f`。第 626 至 655 行以 pcp_context 分支，第 223 至 232 行检查本地行数、调用 PCP all_gather 并读取 hidden_restore_idx。[实机缓存记录](dcat-blue-1214-q4-qfollow-r3-review.json) 的 [取证代码](../../../../tools/weekend_lab/qcache17.py) 在真实 metadata 上确认 pcp_context 为空。此部署没有触发恢复索引，不能以普通 TP 行置零替代。下一步需要独立 PCP 部署和分片归属。
- 34。镜像内 `vllm/config/vllm.py` SHA256 为 `d0e9eb2ff60f21277ce0eeb52d5026844394ae51138637f3a74fd97f3513a8be`。第 1878 至 1880 行将 enforce_eager 下的编译和图模式都设为 NONE，第 2113 至 2119 行清空捕获尺寸。本次显式开启 eager。该条件只排除图编译，不排除显式融合算子。模型专项目录未检索到 addmm 或 matmul_add 直接调用。镜像检索到的 matmul_add.cpp 位于 csrc/third_party/catlass/examples/03_matmul_add 示例目录，不能作为实际融合调用证据。仍须验证运行分发和原形状。拆 K 或输出加噪均无法证明原始融合路径。
- 24。V2 的 `worker/v2/model_runner.py` 第 1369 至 1371 行调用 sampler。`worker/v2/sample/gumbel.py` 第 164 至 167 行在 Triton 核内产生 Gumbel 噪声并加至 logits，第 217 至 242 行返回所选 token。但 vllm_ascend/triton_kernel_overrides.py 第 90、123 行将上游 gumbel_sample 映射到 categorical_sample。对应 ops/triton/sample/categorical_sample.py 的 SHA256 为 bb47a7b5285fe266a3119b254ed53dd6bb0eead44e1d37f991e9b772b30ecf3a，第 211 至 259 行按分块质量与均匀随机阈值选块，第 305 行区分随机与贪心。这两个候选都没有直接暴露指数噪声张量。须核验实际采样后端，不能用改 seed、改 temperature 或改最终 token 代替。若实测仅此分支可用，需另审采样内核定点修改。
- 28、33。模型的 `gbsa.py` 第 114 至 133 行存在直接写输出和先返回再拷贝两条路径，前者要求输出连续且存在 `torch.ops._C_ascend.npu_generic_block_sparse_attention_out`。框架 `ops/gbsa.py` 默认不返回 softmax LSE。候选为核对 LSE、有效块和选中键的归一化贡献。仅改输出不能证明分母被重复累加。CANN 实现中 arch22 的 generic_block_sparse_attention_kernel_arch22.h 第 106 行绑定 softmaxLse。内核重放及 tiling 变更未进行。第 33 行另需实际 launch、布局、页表有效范围及三种形状。
- 38。[本镜像的无设备 ABI 检查](abi-q4.json) 检查了已有 B.3 库及重编产物。B.3 的 hccl_quant.cpp 将值截到正负 1，和原库要求的 INT8 不一致。另已定位历史 `experiments/blue_rows14_40_38_20261201/hccl_quant.cpp`，采用 absMax/127 与 [-128,127]。须在当前镜像复核对应动态库、精确的私有发送缓冲、真实 HcclAllReduce 完成和撤销结果。

## 后续验证

第 38 行的 [TP2 原生通信回执](dcat-blue-1214-q4-qhccl-r1-review.json) 已补齐。真实 HcclAllReduce 第 2052 次调用，两个 rank 的形状均为 2327 × 2048，改动元素分别为 4593216 和 4553098。发送地址与私有缓冲一致，量化后字节与 absMax/127 独立参考一致。原缓冲保持，库已撤销，4 个 token 一致。概率有波动。旧入口变体另存，仅按当前代表统计。

[黄区通用预检](../../../../tools/weekend_lab/q4_field17.py) 在蓝区用容器实际启动引用定位镜像。若用标签，要求标签和已运行容器同时匹配固定配置 ID。若以配置 ID 启动，直接核对完整 ID。蓝区没有保留这个本地标签。[只读实测](q4-field17-blue.json) 核对了设备映射、启动参数、模型只读绑定和所有制品的摘要。工具仅适用于独立 API 进程和显式设备映射，未处理入口脚本将模型路径作为位置参数的情况。启动实参只保留允许字段和整体摘要。黄区运行时仍要采集每个 Worker 的设备型号、实际组、制品和进程身份，并与审查快照核对。禁止将蓝区卡号、激活资格或 DeepSeek 的 TP8 参数用于黄区 Qwen4。
