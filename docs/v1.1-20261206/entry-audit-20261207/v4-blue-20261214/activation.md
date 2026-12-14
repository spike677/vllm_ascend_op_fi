# 组件启用条件与验证顺序

静态范围取完整制品和对应镜像。蓝区列取本次启动参数与已归档的请求。黄区测试列取 [重建脚本](../weekend-20261211/yellow-a3/README.md)，生产列取负责人回传，均未在 .87 复测。待核表示记录不足。表中开启表示配置允许，是否执行须读同一步双 rank 算子与张量记录。

|组件、库行|完整模型与条件|蓝区 TP2|黄区测试|黄区生产|下次验证|
|---|---|---|---|---|---|
|Qwen3.8 文本、量化、词表|Qwen3_5ForConditionalGeneration，64 层 dense，W8A8，词表按 rank 分片|真实权重，8192/8，双 rank 各 1820 个参数，52/65 个公开名见目标|制品待核|待核|核对 16 个 RoPE 名的共享对象，跟踪权重视图到投影和 TP 汇集|
|Qwen3.8 路由 13|intermediate_size=17408，无专家|router、experts 均 0，制品不具备|同制品无|同制品无|不同制品重新核对|
|Qwen3.8 视觉 16、17、20、32|vision_config，图片限额至少 1|image=1，普查文本未触发，rc1 另有实测|待核|待核|真图验证 5 个公开名，追到实际卷积与下游|
|Qwen4 主干、专家、路由 13|Qwen4MoeForConditionalGeneration，40 层，256 专家、top8|真实权重 8192/1，历史专项，当前普查两次外部中止|待核|待核|先恢复只读普查，QSA 压缩、GDN 状态、Router 分数到选择器分开验证|
|Qwen4 视觉与并批|vision_config、图片限额、max_num_seqs≥2|language-model-only、image=0、单序列，部署配置未启用|待核|待核|单独启视觉和批量配置|
|V4 0731 视觉|完整配置无 vision_config|制品不具备|同制品无|同制品无|仅排 16、17、32 和 20 视觉分支|
|V4.1 视觉|vision_config 32 层，vl_model.py:75 要求 vision_n_layers>0 且 image>0|language-model-only，部署配置未启用|未显式关闭，须读实际限额|待核|保留完整塔，启用 tokenizer，图片限额 1，走真实预处理|
|V4/V4.1 主干 2、3、7、9、11、12、15、18、19、20、21、23、27、30、31、37、39|43/40 层，256/384 专家，量化描述逐权重核对|4 层 dummy，V4 wo_b 为 W8A8_DYNAMIC，V4.1 为 FLOAT|W8A8/W4A8，TP8+EP8|同族，需核制品|不能假定所有投影都带 scale，逐层核对有效行、分片、消费者|
|13 非哈希路由|V4 model.py:333,410，V4.1 model.py:213，取父 MoE 的 hash 与实际 gate.weight|V4 0–2 哈希、3 候选，V4.1 读运行时 hash|按真实层核|待核|V4 选 0–4 层，3、4 非哈希。追 F.linear 到选择与 dispatch，内部融合另判|
|V4.1 Engram|engram_layer_ids=[1,14]|主窗为空，组件窗缩表另测|CPU offload|CPU offload|取原层 1、2、20、21，保留一层 Engram，验证哈希、表读和状态|
|DSpark/MTP|V4.1 nextn=3，target=[37,38,39]，需 draft 权重与投机参数|两小样 nextn=0、target=[]|不启 spec5|V4.1 spec5|保留末三层和 draft 的独立配置，核实每次接受或拒绝|
|34 图融合|匹配 shape、图编译和实际融合算子|四实例 eager，部署配置未启用|eager|V4.1 FULL_DECODE_ONLY|同形状开关对照，不能以 split-K 代理代替|
|10 批共享|至少两条同一步同时参与，核对共享尺度|V4/V4.1 2048/1，仅替代变体|V4 4096/1，V4.1 32768/16|V4.1 16，V4 .87 记录 1|蓝区调为 2，同批发两条，读取真实调度 ID|
|6、14、22、26、28、33、35、40、41 位置与缓存|SWA=128，压缩按层，V4 [0,0,4,128]，V4.1 小样 [0,2,1,1]|64 token 不足 V4 层 3 压缩，1184 裸推理不证明跨块写|4096/32768|V4.1 32768|127、128、129、1184 token 对照页号、slot、压缩条目与真实读取，41 先核原文|
|前缀复用和异步调度|需开启对应引擎开关|两小样都关闭|都关闭|V4.1 开启|同前缀两次，核对缓存命中与租约，先只读|
|V4.1 FP4 主 KV|dsa_v41.py:837，device/device_op.py:52,1068|A2 硬件分支不启用|A3 不启用|A3 不启用|A5 保留，普通 SWA 不受此排除影响|
|8 CP 行归属|需 CP>1、实际有效行与 padding 边界|部署配置未启用|未配置 CP|待核|CP 单独验证，EP combine 不等于 CP|
|24 采样|非贪心，随机指数噪声被选择器读取|贪心请求未触发|待核|待核|temperature=1、seed=42，记录 random_sample 和 argmax|
|38 通信|TP 通信组、真实 all_reduce；Native 还需匹配 .so|TP2，入口记录与 Native 分开|TP8、EP8 待核|同组待核|核清预加载 SHA、分组与消费，不借入口成绩|

## V4.1 图片到投影

0.32rc1 的 vllm/models/deepseek_v41/common/mm_preprocess.py:121–161 将图像转 RGB，按 min_pixels=295936、patch_size=14、downsample_ratio=3、max_image_tokens=1024 选网格。常规路径 ImageOps.pad 灰边 127，按宽高比上限分支也可能 resize。归一化到 BF16 后切成 [N,3,14,14]。vl_model.py:117 送入 ViT 和 aligner。vision.py:34–37 逐块摊平，经 Linear(588,1024) 后进入视觉块。函数、行号与文件 SHA 见 [开发记录](development-v41.json)。

|库行|可复用范围|必须单验|
|---|---|---|
|16|低精度计算原语|投影精度代理，不能沿用 Conv3d 计算资格|
|17|可另测预处理补边或输出增益|卷积空间 padding 机理在该投影不适用。图像灰边和卷积 padding 分开报告|
|20|操作数 cast、quant 原语|视觉投影操作数须独立验收，输入缓冲区错用仍走文本|
|32|输入量化可作用于真实 patches|确认展平后消费者，计算精度分支另列代理|

先用非整倍边长的本地图片，不上传原图。记录文件 SHA、实际网格、patch 数、投影输入与输出、首块读取和图像 token 数。没有图片、限额为 0、权重初始化被跳过分别记录。原 67 项预测保持不变。开发验证只在排除外部清理冲突后开始，顺序为 Qwen4、Qwen3.8、DeepSeek。
