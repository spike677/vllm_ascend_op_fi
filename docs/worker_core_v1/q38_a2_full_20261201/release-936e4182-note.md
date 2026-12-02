# R2 开发候选：等待合并窗口强制失败验证

源码：`936e4182560b0ba1d3ca0829f0ea6dd28c0485e4`。

实现清单：`6e32a64297e25c9dc4e78764f8e237639072f54037d800848d2a9bd73d37733a`。记录见 `experiments/q38_a2_full_20261201/release-936e4182-provenance.json`；这是制品追溯，不是 RF 或 P5 资格。

- 固定镜像完整 CPU：631 项，629 通过、2 项按既有理由跳过；记录 `cpu-1796220261971363900.json`，SHA256 `f505a1bc720bbcb0cb2f5a3336207200b1fd79a20b5a4423748b35990b4a3338`。测试源码与提交源码一致。
- 三 wheel 已生成。无设备安装通过，476 个 Python/JSON 文件逐字节核对，14 个持久 provider 从安装目录独立导入。安装记录 `install-936e4182-check.json`。
- Native 三个 ELF 与 R1 完全一致，使用现有已核对 CANN 9.1.0 构建产物；构建 sidecar 不变。
- 源码比较：663 个既有产品文件不变、11 个修改、5 个新增、0 个删除，逐项路径见 `release-936e4182-byte-comparison.json`。
- 第一次 Windows 构建遇到深临时目录下的文件创建错误；在更短的本地临时目录重建成功，未修改代码，失败日志保留在 evidence。

影响范围：RegionLeases/NativeRegions 增加只在启用失败上下文时记录的写入账本；qwen38 持久权重及 row14 真实算子后置证明增加失败捕获，正常算子和数值变换不重放、不替换。持久宿主在固定控制边界统一恢复，并提供可信串行请求入口。控制面异常仍按原协议拒绝；未证明合法返回的模型、通信和 Native 边界保留原异常，可能退出引擎。

审查工具变化：row24 真实消费但分数恰好不变时保留命中；每请求的实际效果要求不放宽。L3 新增原验收到 RF 新进程的证据链校验，不重写旧身份，不以代表项替代旧发布项自身的最终复核。

下一窗口：原 R1 文本继续运行；其结束后的既有文本修复窗口，合并执行已授权强制失败测试及 row24 自身三循环。强制失败通过前不称为 RF。后续 profile 只在候选满足生效任务门禁后使用；最终复核仍以最后确定的 RF 为准。

本候选目录：`experiments/q38_a2_full_20261201/evidence/release-936e4182-r2-short/`，包含三个 wheel、source.zip、candidate-manifest.json、source-manifest.json、SHA256SUMS。最终对外交付仍按 P5 汇总，不以该开发目录替代完整交付。
