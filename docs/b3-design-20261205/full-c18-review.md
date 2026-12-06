# c18：17 单侧 padding 与 26 完整 shape 观测

按最新负责人决定实现。源码清单 `ac24efe408b4a01d3d9bec1f70e7006e3b82fc763a5aa53cc28b94f1318e1cc8`，归档 `1caebe36cfc59ef429264dcd1efba6381bc0c071b90681e30127fe2bdff691ee`，wheel `8baf3739df88a33b55840df31bb2423da0498f90ebdce4f61981583579a8f8ca`。141 项 CPU 通过。

第 17 行在原 Conv3d 前使用私有补零输入；不改权重、偏置或卷积参数。独立 CPU 参考验证 daily/acceptance 的结果、真实消费者、参数字节及 1×1×1 网格；没有裁剪。

第 26 行只增加真实 FIA 原始 shape/dtype/stride、调用 schema、步骤和请求 ID，以及真实 residual 完整 shape。旧的整行等宽守卫不变，因此 3072→5120 仍在写入前拒绝。此候选用于先获取现场 shape；没有提前把推测写成实测，也没有启用新的前缀写入。

文本 c16 队列继续使用其不可变安装包。c18 与 c16 的实现差异见 [逐文件对比](full-c18-comparison.json)：仅 vision、catalogue、acceptance_trace 和 native 的上述改动；其余实现文件逐字节相同。c17 的新增图片请求工具一并保留。

尚无 c18 A2 结果。第 17 行的视觉实测等截图结束；第 26 行先使用短请求取得两个 rank 的完整形状及零写入、恢复、审计原件，再制作合法前缀写入候选。
