# 精度故障注入配套交付

冻结说明见[rc1冻结与黄区接入登记](FREEZE-20261207.md)。不做rc1.1；当前冻结配套包为83c356bb时的12月7日版本，历史ZIP保留。

先下载使用包，读README和docs/user-guide；首次接入的管理员同时需要代码包。两个ZIP先用各自.sha256校验，解压到新目录，再核对包内SHA256SUMS。

|包|字节数|SHA256|
|---|---:|---|
|[demoncat-pfi-rc1-code-20261206.zip](demoncat-pfi-rc1-code-20261206.zip)|12,645,672|c6939a2ac7d6cab19a534632db1c357688d5451ca72070e79eb4e89b21788c72|
|[demoncat-pfi-rc1-usage-20261206.zip](demoncat-pfi-rc1-usage-20261206.zip)|823,047|f1e8f391fced24da21acff7cfc6d520f8a8382801fc8c5a4ff5463e970c939e6|

代码包保留冻结产品ZIP原字节，附Native库、依赖清单、CFE接线和合入说明。使用包提供Markdown/Word/PDF、130个固定请求及恢复/审计/上手辅助脚本。没有新增产品版本、标签或GitHub Release，不切换LATEST。

使用说明20页，训练方法2页，单页附录1页；合入说明9页。审视和验证结果见[用户审视记录](../../docs/precision-fault-injection/user-package-review.md)。正式dcat合入后仍需由集成者完成真实上手验收。本次仅无设备安装、语法、原件回放和打包校验。

[测试报告与原件](https://github.com/spike677/vllm_ascend_op_fi/tree/4ee9c840f59a56526f2b7f6ea9605f3ec99d88c9/releases/b3-screenshots-report-20261206)。
