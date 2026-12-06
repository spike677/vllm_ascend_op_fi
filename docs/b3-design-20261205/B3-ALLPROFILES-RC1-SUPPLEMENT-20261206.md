# B.3 rc1 全组截图补充交付

65个公开名均有日常CFE截图检查记录。新增视觉5项、B8、8K、通信2项全部通过完整logits回归、真实消费、恢复和双rank审计；原56项文本结果保留。没有修改产品，不生成rc2，不改变LATEST。

|身份|值|
|---|---|
|分支|`codex/blue-b3-design-20261205`|
|产品标签|`blue-b3-text-20261206-rc1`（不变）|
|原发行提交|`54c8512545b602322204b4bf88ada03124653781`|
|源码提交|`cf6dc0ace9641661fad41982645acf390dadb2ca`|
|c22源码清单SHA256|`72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458`|
|原产品ZIP SHA256|`a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a`|
|补充ZIP SHA256|`56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85`|
|补充ZIP大小|453694字节|

[下载补充ZIP](../../releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip)，搭配[原产品ZIP](../../releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip)。补充件包含65项固定请求、统一截图工具、完整回归摘要与原件、审查记录、原生HCCL库、验证过的启动参数和归档索引。

解压后先按SHA256SUMS校验，再执行：

```bash
python3 tools/verify_supplement.py <补充ZIP路径> --base <原产品ZIP路径>
```

独立复核已通过：65项名称、请求SHA和原件一致；新增9项逐请求完整logits恢复、消费和审计；B8按实际choice index关联两rank真实请求ID，最大批次8；HCCL二进制匹配c22无设备安装记录。93个冻结文件逐字节不变。

入口资料：[65项清单](rc1-allprofiles-screenshot-list.md)、[截图手册](rc1-allprofiles-screenshot-manual.md)、[逐项验证结果](rc1-allprofiles-validation-report.md)、[字节对比](remaining-profiles-20261206/c22-final-byte-comparison.json)。

B8曾在注入前因工具漏处理0.26请求ID随机后缀而失败，工具修正后w25完整与日常检查通过；产品未改。w22端口工具配置失败、w23隔离控制器竞态及w24的B8失败原件均保留。归档：[w22](w22-closed-archive.json)、[w23](w23-closed-archive.json)、[w24](w24-closed-archive.json)、[w25](w25-closed-archive.json)。

全部窗口已关闭，卡2/5的本任务隔离已撤销。截图服务等待负责人通知再启动。67项验收登记、参数开放不属于本轮。

124已放好并校验的截图目录：`/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/deliveries/rc1-allprofiles-20261206/kit`。未启动服务、未占卡；[服务器校验记录](remaining-profiles-20261206/server-screenshot-kit.json)。
