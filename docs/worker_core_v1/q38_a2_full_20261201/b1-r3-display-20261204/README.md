> 行号勘误：variance_under4 归库行 30；原件目录 row-18 不重命名。api_half 归库行 18，尚未完成本轮截图。

# B.1-r3 显示版

发行前状态见state.json；截图须待r3实机审查通过。黄区本轮继续r2，不切换固定LATEST。

命令保持 `dcat "list fault"` / `show 名字` / `inject 名字` / `query 名字` / `clean 名字`；不增加--json参数。屏幕末行为 `JSON_FILE=/绝对路径`，机器读取该文件。同次操作的完整原件、失败码均保留，不重复执行。

截图顺序：7、14、30，然后2、3、9、11、12、15、19、20、21、22、23、24、26、27、28、30、31、35、37、39、41。共24文本行；40已用于持久类验证，可另补图。文本结束后再B8、8K、通信、视觉。

逐行命令在manual/。PATH与服务目录按r3启动说明一次配置；回答使用标准JSON curl，不附logprobs。基线、故障、恢复三张图依次呈现。clean显示恢复证明，不另截/audit。准备部分的jq/cmp只用于验证，不进入截图。

7、14、30的32-token回答是研究演示，正式产品资格仍按已验证范围，不因展示放宽。query的调用数不是请求数；历史无来源字段显示未知；新会话区分业务/测量/金丝雀。非有限值下NLL/PPL显示N/A，完整数值原件不变。

黄区套件迁移文件在yellow-compat/：决定切换r3后才更新。ELF未进入registry的语法拒绝继续按ELF原返回码审查。

最终产品源码为ae94099a。最终证据见a2-review.md/json、cpu.json、install.json、optional-install.json；history/保留候选修正前记录。candidate/是构建阶段原始记录，最终发行判定以manifest和独立ZIP检查为准。截图服务未启动、卡位监控已撤销。
