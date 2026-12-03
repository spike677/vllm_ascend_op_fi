# 黄区审视反馈模板

本轮仅审视P5-A验收许可路径的命令格式/CFE/返回码；不要求黄区常规复审蓝区原件，不授予A3或免许可资格。当前附件没有附上所指“第三节”正文，以下按本轮审视范围整理，可直接填写。

```text
审视版本：r1.2
基线标签：blue-q38-a2-v1-rf-p5-20261202
蓝区审视包ZIP SHA256：
黄区dcat ELF文件名、版本/提交、SHA256：
实际安装三wheel名称及SHA256：
CFE文件名和SHA256：
L3文件名和SHA256：
使用模式：PRODUCT_ACCEPTANCE_ONLY
是否仅离线解析 / 已连接可信socket：
服务profile、TP、硬件和软件栈（若已连接）：

1. 命令格式总判定：通过 / 需调整 / 无法判断
list fault：
list fault (all) values (true)：
list fault (class) values (<实际class>)：
query fault：
48项规范名及section是否全部解析：

2. 逐项问题（无问题可填“48项一致”；有问题每项一段）
机制规范名：
profile：
CFE section：
命令原文（show/inject/query/clean）：
预期exit和body拒绝码：
实际exit和原始输出：
问题层次：ELF解析 / CFE模板替换 / registry / bootstrap接线 / 产品运行时 / 未确定
最小修改建议：
原始终端记录字节数、SHA256和黄区保留路径：

3. CFE替换与返回码
$var$必需变量、shell引用是否保持单参数：
#var#可选片段为空时是否正确：
模板程序是否为dcatpfi-registry：
0 / 2 / 4 / 5 是否正确保留：
101是否映射为4（未测填未测）：
未知机制 / 不支持数值参数 / 重复inject / 重复clean：
若有真实操作，之后readiness与逐rank audit结果：
未运行的检查及原因：

4. 接入
三wheel导入路径是否有源码遮蔽：
authority在本地可信初始化的安装位置和鉴权来源：
会话socket归属和权限：
验收permit安装/移除是否完成：
registered.cfe和l3.json是否仅按格式审视（本轮不得声称免许可运行通过）：

5. 下一步
黄区是否确认现有命令格式可用于演示：是 / 否 / 待补
需修改的精确命令、预期输出形状：
负责人可否转达“语法确认完成”：
```

不要手工补造输出或身份字段；没有测到写“未测/未观测”，原始记录留黄区。若需要改命令格式，仅列出前端变化；公共运行时问题单独说明实际触发顺序。只有负责人转达语法确认后蓝区才开始阶段4演示服务。
