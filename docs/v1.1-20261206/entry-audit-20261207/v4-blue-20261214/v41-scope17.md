# V4.1 部署差异与可检验边界

核对的是蓝区配置 ID `sha256:d5492ecfdb3071ff2d4bae3f849245014c54b63035d9eefb35243869461ddae1` 中的安装源码。[小样清单](dcat-blue-1214-v41-increment-r4-input.json) 对应 TP2、EP2、dummy、eager、单请求和文本模式，层映射见 [构造程序](../../../../tools/weekend_lab/v41_micro.py)。实际 A3、TP8、EP8 和现场权重分别验证。

|库行|已检查的路径和局限|要补的证据|
|---|---|---|
|3、13、22|非哈希 MoE 的路由噪声已在量化小样验证。共享专家和旋转位置误读的旧试验把部分权重切为 BF16。|在原量化路径确认非零门控、实际 QMM 输入、旋转前后差异和后续真实使用。BF16 的证据继续单列。|
|6|当前小样最大长度 2048。第 22 行读前一位置，不能代替 4096 周期回绕。|长窗口另设 8192，保留 4095，对比 4096、4097 所取表行。|
|8|安装文件 `attention/context_parallel/dsa_v41_cp.py` 第 139 行要求 PCP 组大于 1，第 341 行按 hidden_restore_idx 还原 gather 后的行。此部署没有开启 PCP。|启用对应并行模式后，从实际 padding、恢复索引和消费者确定行归属。|
|14、15、40、41|查到 `attention/dsa_v41.py` 第 378–381、424、708–742 行，从旋转后的联合 KV 经过 SWA 页写入进入 SparseFlashMLA。只在未压缩层、单页 64 行、无重排时替换消费者的私有页，原缓存必须保留。|末 64 维、两槽错写、末列损坏分别核对。联合 KV 不可直接归为独立 K 或 V。第 15 行另需真实共享别名和更新丢失证据。|
|16、17、32|视觉塔存在。`vl_model.py` 第 83、125 行创建并调用 ViT。`vision.py` 第 34 行 PatchEmbed 使用 Linear。[真实预处理 CPU 记录](vision-cpu.json) 的 1521 × 588 输入经过 addmm。当前文本实例没有图像请求。|视觉配置可另验切片空间关系和线性投影，不能把 addmm 直接记成 Conv3d 或卷积 padding。|
|20、37|索引投影的真实 QMM 可检查输入和动态尺度。旧 `activation_quant` 的 floor 分支同时放大尺度 64 倍。|单独替换末行输入。另在 per-token 原始尺度下只改变舍入。|
|26、28、33|第 716–742 行调用 npu_sparse_flash_mla，带 sink 和可选压缩缓存，关闭 LSE。当前接口返回结果，无原生 FIA 目的地址实参。|确认内核写入实参、实际 sink、选中键和归一化、decode 页表及归并分区。直接减半不能证明分母重放。|
|34、39|`vllm/config/vllm.py` 第 1691–1693 行在 eager 模式关闭编译和图。模型目录没有直接调用 matmul_add 或 addmm 的代码。底层仍可能有融合。|需要同形状、同输入的融合开关及真实累加证据。截短 K 不证明内部溢出。|

安装文件 SHA256

- `attention/context_parallel/dsa_v41_cp.py` ・ `c39d615f0375d21bc76cf510db19663b6f5784ad7ccdf711004c5673240a260a`
- `attention/dsa_v41.py` ・ `9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579`
- `models/deepseek_v41/vision.py` ・ `b40a59a5a3bb8adf47cbcfaf024bc1d557db9dcf3ba89a519a6591f5906d9562`
- `models/deepseek_v41/vl_model.py` ・ `478009a71b95ec233610332a90cad5c8fde98d830dfe2fa5611d113a42830c6b`
- `vllm/config/vllm.py` ・ `573692a80364d5c373321754c6213b4792ae292ba6aea7d6573ae013c2c71ae9`
