# r2 文本截图会话

服务已按手动流程启动；23机制AVAILABLE、两rank初始审计归零。当前没有注入，卡位隔离到北京时间18:38:52。完整记录见startup-review.json。

开始前在124宿主执行一次：

```sh
export PATH=/opt/tool_0113_r2/dcat:/opt/dcatpfi-r2/venv/bin:$PATH
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONIOENCODING=utf-8
unset PYTHONPATH DCAT_L3 DCAT_SOCKET DCAT_SESSION DEMONCAT_RUNTIME_DIR
dcat "list fault"
```

按7、14、18，再按下表剩余21行执行。row*.md的“准备与校验”不截图；审计截图只有curl，读取的是实际socket。参数及dcat命令格式不变。每行请求和响应保存在OUT目录；结束后执行准备部分的verify_row_restoration。失败保留JSON、退出码和宿主原件，不自动重跑，不继续注入。

服务加载时的金丝雀/census属于启动，不算截图实测。当前没有代负责人执行inject。实际顺序与结论写入manual-report-state.json和report-session.md；在负责人执行之前全部NOT_STARTED。

| 顺序 | 库行 | 命令 |
|---|---|---|
| 1 | 7 | [row7.md](manual/row7.md) |
| 2 | 14 | [row14.md](manual/row14.md) |
| 3 | 18 | [row18.md](manual/row18.md) |
| 4 | 2 | [row2.md](manual/row2.md) |
| 5 | 3 | [row3.md](manual/row3.md) |
| 6 | 9 | [row9.md](manual/row9.md) |
| 7 | 11 | [row11.md](manual/row11.md) |
| 8 | 12 | [row12.md](manual/row12.md) |
| 9 | 15 | [row15.md](manual/row15.md) |
| 10 | 19 | [row19.md](manual/row19.md) |
| 11 | 20 | [row20.md](manual/row20.md) |
| 12 | 21 | [row21.md](manual/row21.md) |
| 13 | 22 | [row22.md](manual/row22.md) |
| 14 | 23 | [row23.md](manual/row23.md) |
| 15 | 24 | [row24.md](manual/row24.md) |
| 16 | 26 | [row26.md](manual/row26.md) |
| 17 | 27 | [row27.md](manual/row27.md) |
| 18 | 28 | [row28.md](manual/row28.md) |
| 19 | 30 | [row30.md](manual/row30.md) |
| 20 | 31 | [row31.md](manual/row31.md) |
| 21 | 35 | [row35.md](manual/row35.md) |
| 22 | 37 | [row37.md](manual/row37.md) |
| 23 | 39 | [row39.md](manual/row39.md) |
| 24 | 41 | [row41.md](manual/row41.md) |

文本25行对应23个不同机制，15/27和28/35共用机制；row40已复测，可按manual/row40.md另补截图。文本截完后才切B8、8K、通信和视觉。
