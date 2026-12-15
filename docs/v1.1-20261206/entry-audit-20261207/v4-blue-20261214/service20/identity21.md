# 首次只读误拒和修正依据

2026 年 12 月 15 日，蓝区只对授权的量化投影批开展定点回归。旧包及 dev1503 资格判断不变。

## Qwen4 首窗

[qad1 原件摘要](qad1-review.json)记录 659.97 秒，包含完整 8 题预热、流式、取消和聊天请求。随后两个 Worker 的 9 个变体都在只读发现阶段返回 SERVICE_MODEL_UNKNOWN，Runner 已识别为 V2。未生成许可、未执行 inject、没有需要还原的写入。任务正常退出，撤销卡位监看，卡 2 和 5 的进程列表均为空。旧窗口的 release.reason 包含 window_timeout 前缀，这是控制器预填的阶段名。实际失败点是 service_trial21.plan 的 UNREVIEWED_SITE，距窗口到期尚早。后续窗口把准备阶段改为 admission_setup，原件保留。

|配置依据|核对结果|
|---|---|
|原件归档|be77609ae647d90b751b4829cd4d4117e5d377c870a9dbd63d6bc14e5f72585f|
|Qwen4 config.json|14f1a7430d1af641c545ad54bff3c0541994dc5a8061cd58245ff6f484a0b1ba|
|动态模型配置指纹|e0624f389f99e577e5ffd00b5b942649d83ba5dac6a907c01e0e2afedd4a9a6b|
|假设未转换时的指纹|3337bece302e1b741c80bd327e5fe6abdba03389f3f6ae29a3db0a7ead5ebb2b|
|无扩展对照 plainq2|索引投影尺度从 FP32 装入 BF16 参数的提示 20 次，和 n2、qad1 各 20 次相同。这是加载期提示，不能替代 QKV 的主、派生尺度核对|

## 两条实际配置路径

两份 Qwen4 镜像的 vllm_ascend/patch/platform/patch_qwen4_config.py 字节一致，SHA256 为 ec1a043c9dbdc905dc03dd06789c06b210643c992b1c392137dec2a33bc2f354。第 11–24 行注册 Qwen4MoeConfig，from_dict 使用 Qwen4ExpConfig，将内外层转换为 qwen4_exp_text、qwen4_exp，保留 Qwen4MoeForConditionalGeneration。按实际模型 12 个文本字段重算，得到与两个 Worker 相同的指纹。仅承认这对类型和发布配置的原配对，混搭类型、其他架构均拒绝。镜像源版本和实际硬件仍分别检查。

V4.1 量化小样 config.json 的 SHA256 为 5513c7f49b4bc3d5bb51619171e3ba710a71532a5cf7084b3c7ca6df6af656da。两份镜像中 vllm/transformers_utils/configs/deepseek_v41.py 的 SHA256 均为 0eca0d67503f92e668078626ea60856aaa2a5f2afff87d565f6c02e08eb88630。第 8–36 行 DeepseekV41Config 合并文本字段，跳过嵌套 model_type。get_hf_text_config 返回同型配置。实测内外都是 deepseek_v41，架构为 DeepseekV41ForCausalLM，指纹为 78d99641bae144d2974e317b5eca2dd855d74eb42d4f4c2c99a524e5805c39ab。展平形式须同时为 DeepseekV41Config。原生嵌套形式另有正例。第一个索引源、压缩比例、复制投影和 EP 归属仍单独核验。

## 复测边界

[dev1505](build-dev5.json) 在 f64b7adfa 修复模型身份，记录实际外层、文本类型及架构，不变更数学计算、强度、缓存和恢复要求。镜像检查先执行插件注册，再使用该镜像的 get_config 和 get_hf_text_config 读取只读挂载的模型配置，调用安装制品的 identify。见 [Qwen4 A2](tp8-q2-dev5.json)、[Qwen4 A3](tp8-q3-dev5.json)、[DeepSeek V4.1 A3](tp8-v3-dev5.json)。这些记录均未加载权重，也没有设备调用。

[离库安装与回退](install-dev5.json)逐字节核对 401 个 Python 文件。[CPU 单测](cpu-dev5.json)通过 34 项，Linux socket 例由容器里的 7 项 Linux 测试补验。第一次 Windows 隔离测试缺少本机 VC 运行库路径，第一次八进程从开发解释器继承重复 distribution，被安装身份守卫拒绝。复验显式指定本机运行库，并在隔离解释器只提供独立安装目录和必要依赖。保留安装守卫。[CPU 全组测试](cpu-dev5-groups.json)通过 50 项，包括乱序非连续 rank、单 rank 拒绝、复制权重不一致、超时、恢复失败和撤权后清理。没有新增生产许可。

实测先从未授权的只读清单核对站点、TP/EP、布局、Worker 启动身份及逐 rank 见证。仅向已获授权的独立测试副本提供本次见证。每个变体分别经 dcat 和 CFE 调用，最后一轮持久权重例在消费后撤销开启权限，再用原 owner 和代际清理。清理后再次发现应回到只读，所有新请求必须正常完成。共同的带载检查只允许 3 个代表项。现场 TP8、A3、真实 ELF、跨机控制及闭源读者单独待验。
