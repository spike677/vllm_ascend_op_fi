# P5-B.1 黄区套件交接验证

套件已在蓝区 A2 TP2、Qwen3.8 W8A8、0.26 / CANN 9.1 上完整实跑并独立复核。黄区按上级 LATEST.json 的 READY 与 SHA 取件，再按 yellow-plan.md 执行；蓝区模拟 dcat 的结果不冒充黄区 ELF 验收。

- 产品标签：blue-q38-a2-v1-p5-b1-20261203-r1，发行提交 115731cc790085eed480838eef9117f517109a3d。原主包和四个 wheel 未改。
- 套件运行代码提交：1765b036。ZIP SHA256：`f10dfa70930dcc75e99fb83c4a4088e7f9c721bfdc4514d337fe48f0aa725e02`。
- 套件清单 SHA256：`ecfc2df5bf7c3f8ffde4d4fb87a8a1c0ee918ddc4afc0cad581eae15737f38cf`。320 文件在 Git、ZIP 与实跑目录中一致。
- CPU：7 项通过。无设备容器：全部脚本空跑通过，安装目录正例、错误路径负例和 CANN 映射检查通过。见 kit-cpu-r5.json、kit-nodevice-review.json。
- A2：host_setup → start_service → T0–T7 → rollback 全部通过。安装检查481文件一致；双 rank 产品导入均来自安装目录。
- T2：49项命令全部核对，36项可用于本次文本 profile，13项明确拒绝并给出独立 profile / 目标缺失原因。不是49项新资格。
- T3：18.variance_under4 产生乱码；T4 row14 和 T5 module_input_gain 产生数值变化。三项均 clean=0、OFF精确、金丝雀精确、双rank资源归零。
- T6：重复inject、重复clean、未知机制、不适用机制返回4，带参数返回2。T7：30个连续请求，query 7042字节，计数完整，clean与OFF恢复通过。
- 回滚：容器exit 0、未OOM、隔离撤销，CFE恢复原SHA。测试入口为 /opt/tool_0113_kitcheck/dcat，venv与socket也单独设置，未使用截图目录。
- 截图：after-kit 12文件SHA全部不变；服务今晚不启动。明早负责人确认启动前，还须再执行before-morning-demo检查并写状态。

T8/T9/T10只做了无设备脚本检查；本窗口未执行可选测量、全项注入或TP4实机。Native三项通过本轮配置和映射检查，本窗口的实际效果项仅T3–T5，不把配置成功写成新增Native效果验收。

独立审查见 kit-a2-review.json；下载完整归档后又核对425份阶段证据、命令返回码、效果、恢复和审计，见 kit-independent-replay.json。完整原件保留在 /home/dcat-overnight-20261203/kitcheck-r5；归档39747384字节，SHA256 `6e71c33d6d2772ea24b013efc5a5616cbd6135e8a34eb1e0c2fd04c79107ee55`，蓝区D盘工作区也保存了逐字节副本。

历史失败不删除：r2是CANN overlay映射身份无法证明；r3是工具安装目录误判；r4是全项能力查询超过旧660秒等待预算。最终r5独立完成全流程，不拼接前三轮结果。CANN原镜像字节只读挂回原路径的来由及黄区注意事项，见 overlay-runtime-note.md 与 overlay-comparison.json。没有改变产品注入算法或恢复协议，也没有绕过映射门禁。

套件manifest中的NOT_READY_UNTIL_EXACT_KIT_A2_VERIFICATION是打包时的放行条件，保留其已测字节；当前交接状态以LATEST.json及本次验证记录为准，不为改一个状态字符串重打ZIP。
