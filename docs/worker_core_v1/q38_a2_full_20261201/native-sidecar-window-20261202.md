# 冻结 Native 库的部署身份材料

后续 Native 窗口携带既有 `dcat-native-build.json`，不重新编译、不改冻结 ELF、不补写旧回执。原件来自已审定的 `rc3-r8-2-effects-20261126/docs/worker_core_v1/native_build_metadata_d9aa_20261126/`，本工作树保留逐字节副本 `experiments/q38_a2_full_20261201/native-postwrite-sidecar.json`。

- sidecar SHA256：`c61f1a27a78e27d65cb714f786a5f1015d64754550460027097ad0b04a973ea9`
- 原始构建回执 SHA256：`e9b36098fe658dc2de1ef3ba3e894cbc2dcfd6845771c926ed5c8f4764f643eb`
- 实际 postwrite ELF SHA256：`d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274`
- CANN：9.1.0。来源记录见 `native-sidecar-provenance.json`。

修改只在窗口构建和无模型预检工具：核对原件 SHA、库 SHA 和 CANN 后携带到 `native/dcat-native-build.json`；文本 Native profile 缺失或不匹配时，在模型加载前拒绝。sidecar 是部署构建证明，进入窗口源码清单以及既有 Native 部署身份核对，不替代实际库哈希，不授予资格。

冻结产品身份仍为 `57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`。正在运行的首个 B8 快照不变。新增错误 sidecar 负例连同产品/工具身份检查，CPU 3/3 通过，记录 `cpu-1796198165029474100.json`。Native 实机验收仍待对应最终 profile。
