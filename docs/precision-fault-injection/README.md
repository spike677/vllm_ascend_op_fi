# B.3 rc1 文档审阅包

本目录从blue-b3-text-20261206-rc1开出的文档分支维护，产品代码不变。正式在线地址待负责人确认。

|文件|用途|
|---|---|
|appendix-v050.md / .docx / .pdf|一页使用说明附录|
|user-guide.md / .docx / .pdf|完整在线使用说明与65公开名|
|training-configuration.md / .docx / .pdf|训练配置方法独立副本|
|design-supplement.md / .docx|12类设计缺口与65项映射|
|merge-note.md / .docx|集成者用文档合入、CFE接线、正式dcat验收与旧名对照|
|user-guide-evidence-65.json|65项实测分母、效果、日常吞吐与来源SHA|
|user-guide-review.json|使用说明修订2的历史检查|
|audience-training-review.json|单一用户入口与训练章节修订的历史检查；本次见user-package-review|
|training-evidence-summary.json|两轮实际安装版本核对摘要，区分参数、函数和公开证据|
|catalogue-65.json|逐项固定配方、语义范围和SHA|
|internal-recipes-67.json|全部67个内部配方及各自SHA|
|upstream-source-index.json|训练上游固定commit、逐文件SHA和链接|
|stage2-review.json / stage3-review.json|原始交付的历史检查；使用说明修订2见user-guide-review.json|
|user-package-review.md / .json|八项用户任务审视与本次打包验证|
|github-package-download-verification.json|固定提交下载两个ZIP、外层及包内SHA复核|
|environment-compatibility-review-20261207.md / .json|环境兼容性代码审查、只读预检验证与产品缺口|
|package-tools/|使用包辅助脚本和代码包安装示例|
|SHA256SUMS|发布文件完整SHA256，文本按Git中的LF字节|

下载同一提交的文件后执行 sha256sum -c SHA256SUMS。使用说明、训练方法、附录同时交付PDF；其余渲染PDF仅用于本地检查。配套代码包和使用包见[下载目录](../../releases/demoncat-pfi-rc1-20261207/)。在线地址与正式ELF集成实测待确认；训练补丁及CANN已按第二轮摘要更新，原件ZIP未复核，详见证据索引。图模式、MoE、PP/DP/EP、TP4实机与训练运行时注入不在本次实测结论内。
