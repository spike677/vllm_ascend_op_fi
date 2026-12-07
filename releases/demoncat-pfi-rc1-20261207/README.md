# 精度故障注入配套交付（环境预检修订）

冻结说明见[rc1冻结与黄区接入登记](../demoncat-pfi-rc1-20261206/FREEZE-20261207.md)。不做rc1.1；当前冻结配套包为83c356bb时的12月7日版本，历史ZIP保留。

使用包先看docs/user-guide；管理员同时取代码包，校验→环境预检→安装→按合入说明2.1选择A/B入口。下载两个ZIP及各自.sha256到同目录，sha256sum -c逐个校验；解压后再验证包内SHA256SUMS。

|包|字节数|SHA256|
|---|---:|---|
|[demoncat-pfi-rc1-code-20261207.zip](demoncat-pfi-rc1-code-20261207.zip)|12,651,175|f756c6814466f71d33c95472ffd460370d5282f607f2253462c26350669ce102|
|[demoncat-pfi-rc1-usage-20261207.zip](demoncat-pfi-rc1-usage-20261207.zip)|838,379|763b2303cd90e40a9121c2d9b89fce485381c53dfd509a42e7214488df5e1ad2|

本次新增scripts/check_environment.sh及标准库Python实现，完善环境匹配、list/show/inject判断边界和HCCL适配缺口。使用说明21页；合入说明10页。原rc1 ZIP SHA仍为a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a；旧交付保留，不改产品、标签或LATEST。

预检只检查元数据与SHA：实际组合匹配返回0，未知或差异返回1，配置错误返回2。不同组合仍需适配与验收。[审查及产品问题清单](../../docs/precision-fault-injection/environment-compatibility-review-20261207.md)。[测试报告](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)。
