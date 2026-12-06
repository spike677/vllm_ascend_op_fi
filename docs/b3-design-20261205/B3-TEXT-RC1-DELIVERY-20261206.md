# B.3 文本 rc1 交付索引

采用c22，第26行纳入；65个公开名，56项文本截图就绪。B8、8K、通信、视觉及验收登记仍按后续安排执行。LATEST不切换，截图服务等待负责人通知启动。

| 项目 | 身份 |
|---|---|
| 分支 | `codex/blue-b3-design-20261205` |
| 冻结标签 | `blue-b3-text-20261206-rc1` |
| 源码提交 | `cf6dc0ace9641661fad41982645acf390dadb2ca` |
| 最终源码清单SHA256 | `72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458` |
| ZIP | `releases/blue-b3-text-rc1-20261206/blue-b3-text-rc1.zip`，12,627,904字节 |
| ZIP SHA256 | `a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a` |
| B.3 wheel SHA256 | `48136b1201fc06e1e3ddb7b0a9e533a88f3f4ca2fdea330673e9daf73b36d6f7` |
| Native SHA256（未改） | `d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274` |

发布提交以本标签指向的提交为准；源码提交与发行提交分开记录。

## 验证结果

- c20八项完整回归全部通过，见[c20结果](c20-eight-results.md)。
- c21五项完整回归通过，55项日常入口检查全部通过，实耗17分11秒，见[c21结果](c21-daily-results.md)。
- c22的第26行16/16回答变化；两rank各16层applied=consumed、failed=0；最大故障/基线耗时比2.950，无HCCL错误；完整logits逐位恢复、跨rank哈希一致、审计归零。26、20、41日常补跑全部通过，见[c22结果](c22-results.md)。
- 最终159项CPU、Linux无设备检查通过。Git源码、候选归档、wheel逐文件相同。ZIP中的独立校验程序已从ZIP提取并运行，通过93个源码文件、依赖、原件、请求顺序和56项清单检查。
- 56项由53项c21结果的字节证明迁移，加上26、20、41三项c22新结果组成；逐项来源写入`screenshot-ready.json`。这些是日常截图证据，不授予验收登记。

第26行整块写入residual[:T]，前3072列来自同层同一步FIA，后2048列保持原值。show明确最大3276有效行；超限写入前整次拒绝。owned_copy/complete_copy、第20/41路径与Native二进制未改。

## 取件和使用

1. 按上述新标签取件，先核对ZIP SHA256。
2. 解压后运行`python3 tools/verify_bundle.py <ZIP绝对路径>`；该程序不需要NPU或源码工作树。逐文件清单见`manifest.json`、`SHA256SUMS`。
3. 按[screenshot手册](rc1-screenshot-manual.md)准备文本服务。日常命令保持`dcat "show/inject/query/clean <新名>"`与`dcat "list fault"`。
4. 只使用`screenshot-ready.json`中的56项及随包请求。推理脚本保持4→8 token顺序，保存全部原件，再显示已确认有变化的结果；不要插入额外请求改变稀疏选点的调用序号。

包内包含最终wheel及源码、三个基线依赖wheel、Native和构建说明、65项CFE、新旧名称表、字节比较、CPU与安装记录、三个关闭窗口的原件、56项请求、截图手册及独立校验工具。

w19/w20/w21均已关闭，卡2/5隔离已撤销，全部原件保留。未启动截图服务。
