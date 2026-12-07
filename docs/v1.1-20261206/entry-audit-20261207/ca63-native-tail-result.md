# 第41行 Native KV 尾部：实机独立复核通过

ca63-native-tail-w54 用时 588.42 秒，inject 3.760 秒、clean 0.317 秒。两个 rank 各16目标，applied=consumed=1232、failed=0；计数按实际生成步骤逐请求核对。故障采集各112条真实链，写入后、恢复前的 FIA 读取与外层算子实参和返回严格一致。

16组4/8 token 请求的基线、故障、恢复完整回答和logits均与c22原件逐位一致，恢复等于基线；双rank最终审计归零。窗口已关闭，卡2/5无进程。原Native实现与库未修改，只修观测和证据关联。

- 独立复核：[ca63-native-tail-independent-review.json](ca63-native-tail-independent-review.json)
- 源码清单：`5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`
- wheel：`c0b9c31a5e58101360bb5f4b3689de590cb36b1de63485fadefd64132e1eb574`
- 原件包：3,546,713字节，`ecfed3d5ff9516a6889e56659b2bd84e6368e55ae36b7842f008eee831550994`
- 原件清单：`48805b5466316c3f01bea3fc347eebbecfc36cb39fca045c4d33fdfdc3fbd615`
- CPU 658项无失败（本地3项服务依赖转容器）；无设备容器658/658。

累计A2故障及恢复61/65；最后窗口内10/38契约、1/65名字可开启。现在无验证服务运行，当前可开启0/65。不授予L3，不修改rc1、标签或LATEST。
