# B.3 rc1 截图与测试报告交付

日期：2026-12-06。产品基线标签 `blue-b3-text-20261206-rc1`，发行提交 `54c8512545b602322204b4bf88ada03124653781`。

33项手工验证：28项输出变化，5项结构化非有限值；66次恢复比较通过，两rank清理审计通过。本轮不宣称答案错误、不包含NLL/PPL测量、不替代L3登记。

## 阅读顺序

1. `B3-计算故障注入测试报告.pdf` / `.docx` / `.md`：118页报告，包含每个用例的实际截图。
2. `截图核对记录.md`：105个必需位置齐全；P7取自Excel；N45和G4 N9版本差异已核对。
3. `B3-截图采集清单.xlsx`：负责人保存的已填图版本，字节未改。
4. `manifest.json`：每张图的文件名、sheet、cell、公开名、类型和SHA256。
5. `case-results.json`：本轮三阶段响应及控制回执；`regression-evidence-index.json`和`checks/`：历史开发回归与审查迁移证据。
6. `b3-screenshot-originals-20261206.tar.gz`：528个服务器原件；`SHA256SUMS`：包内文件校验表。

`originals/`保持106张原图名称和字节；`embedded/`保留Excel中的107张图片。B_2_old未纳入。完整内容在交付ZIP内；分支上的报告和图片副本方便在线阅读。

已按负责人“允许上传”发布到公开仓库的独立交付分支。原始截图及证据保留其内部路径、端口和主机标识，未对原件打码或改写。文档新增的总结尽量采用通用环境名称。冻结产品、Native、原标签、主分支和LATEST均未改变；截图服务保持停止。

修订2新增：测试流程图（无组网图）、33个命令目录、手工截图操作手册、Excel说明原文、第14/40行计数解释、配置故障第1/8行原件审查。

[产品ZIP](https://github.com/spike677/vllm_ascend_op_fi/raw/54c8512545b602322204b4bf88ada03124653781/releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip)，SHA256 `a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a`。
[补充ZIP / KIT](https://github.com/spike677/vllm_ascend_op_fi/raw/fcab96a0413c7250b45d8c85bc9a0907b138ae4a/releases/blue-b3-allprofiles-rc1-supplement-20261206/blue-b3-allprofiles-rc1-supplement.zip)，SHA256 `56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85`。

## 初始化与执行顺序
