# c17 视觉执行器准备

源码清单 SHA256：`4a8aa2d3571ffc95bc84179e5ebfaca3c0b6c4c7e9142118ec114b82a5e1079c`。
归档 SHA256：`bf2b059b9fc9bbd03d4cecd7f4ea2128e7bb2f6980c006fd6d92d9e6c5f79357`。
wheel SHA256：`5af7c96b1c64b5b01b9bd9724788df4589ced1ba3433e42c3af15a1051c5119f`。

CPU140项通过；85个源码文件。相对c16仅修改测试工具，wheel内39个产品实现文件逐字节一致。新增图片执行器走真实 /v1/chat/completions，固定PNG原件SHA、同一图片和问题、4/8 token与seed42；按实际chat请求ID取两个rank的完整logits，保留原始请求/响应及恢复对照。聊天回答规范化为比较用text字段，避免把所有message错误当作None而漏报效果。

CPU包含实际执行器的图片请求/原件落盘测试（HTTP为测试替身，不是NPU实测）、缺rank、错请求ID、缺logits、错图片SHA和非有限值无虚假文本等检查。标准inject、clean、审计、看门狗和断点沿用既有执行器；文本提示词格式不变。未改视觉机制、范围或padding语义。

c16仍保持原字节，可在仅获准c16上传时先做文本验证。c17尚未上传；同范围修订上传授权、Linux无设备与视觉NPU验证均待完成。
