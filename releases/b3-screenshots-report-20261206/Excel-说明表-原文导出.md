# Excel“说明”表原文导出

以下为已保存工作簿原文，不修改旧表。当前修订见 SCREENSHOT-MANUAL.md：O图已改为可选；本轮截图已完成；01a85efd…是标签对象，发行提交为54c85125…；历史“未开始”描述不作为当前状态。

## B.3 截图说明与冻结版本


## 待负责人确认 · B.3 rc1 · 本轮尚未启动截图服务


## 项目
内容

## 执行前
先确认本表，再启动 B.3 服务。B.2 的表、截图、安装目录均保留。此清单尚未进行新一轮 NPU 截图，Q/R 列由截图后填写。

## 数量与单元格
41 行中执行 29 行，另做通用能力 4 项：共 132 张用例图 + 6 张公共图 = 138 格。主表按库行升序排列，Excel 行号=库行+5；与 B.2 旧图地址不同，不混贴。

## 操作顺序
每行 H 准备并采基线 → I 拍 A → J 拍 B → K 拍 D → L 拍 C。每个阶段均先发 4 token、等待完成，再发 8 token。C 在 clean 后拍，不再运行 dcatpfi-effect。

## 配置顺序
先文本，再视觉/B8/8K/通信组合配置；各配置内逐项串行。实际分配：8k：6；b8：10；communication：38；text：2,3,7,9,11,12,14,15,18,19,20,21,22,23,24,26,30,31,35,37,39,40,41,G1,G2,G3,G4；vision：16,17,32。切换由Codex完成。

## 会话初始化
set -o pipefail
set -o noclobber
export KIT=/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/deliveries/rc1-allprofiles-20261206/kit
# 负责人确认后，Codex 提供 URL 和 B3_CONTAINER；此处不启动服务。
: "${URL:?先填写本次服务地址}" "${B3_CONTAINER:?先填写本次容器名}"
export SESSION="$HOME/b3-screenshots-$(date +%Y%m%d-%H%M%S)-$$"
mkdir "$SESSION"
dcat() { docker exec -it "$B3_CONTAINER" python -m dcatpfi_tools.dcat_compat "$@" --cfe /evidence/b3.cfe --registry-cli dcatpfi-b3-registry; }
command -v curl && command -v jq && command -v sha256sum && command -v cmp

## 复制命令
在对应命令格按 F2，或从编辑栏复制全部文本；粘贴到同一 Bash 终端。H/I/J/K/L 为命令，不要复制标题。每一步确认退出码为0再继续；不要重新执行旧阶段覆盖文件。

## 图片位置
A→M，B→N，C→O，D→P。使用 插入→图片→放置在单元格中；不支持时用浮动图片并设置“大小和位置随单元格改变”，一格一图，不排序/插行。截图保留命令、公有名和结果。

## 请求与题目
使用 KIT/requests 下原始请求文件，不编辑 prompt、图片、seed、temperature 或 max_tokens。基线不能跨机制复用。备注中的变化数分母2是选题的4/8 token两次请求，不是历史16请求统计。

## B8
第10行每阶段发两次批量请求：4 token整批8题完成后，再发8 token整批8题。保持包内题目顺序，展示按 choice index 排序。分母2指两批，不能当成2道题。

## 视觉
第16、17、32行每次请求前 POST /reset_encoder_cache，走 /v1/chat/completions。不能使用纯文本服务。组合配置保留视觉塔，禁用 prefix cache，处理器缓存为0。

## 故障开启期间
只发本行规定的4→8请求序列，然后query、clean。不插入测量/健康探测/其他推理请求；npu-smi为只读设备查询，可在故障开启时拍公共图。不要另开客户端自动轮询推理。

## C 图判定
三阶段按 choice index 展示。cmp仅比较规范化回答、token_ids和finish_reason，不比较request id/时间；不代表完整logits逐位恢复。4和8两次均一致，再写“clean后恢复”。

## 非有限值
jq同时显示status、error、reason、choices；NONFINITE_RESULT为结构化非有限值，不能把空choices解释成普通空回答。其他HTTP/JSON/契约失败停止该项，保留原件。

## 失败处理
命令失败后先保留输出和错误，停止后续请求并联系Codex；故障已开启时优先正常clean。clean失败或recovery_required时不继续下一项、不绕过守卫；由Codex处理服务。新一轮必须新OUT目录。

## 结果填写
Q填写本轮实测结论和4/8恢复结果；R填写异常、处理、原件路径。历史选题证据放G列和配套报告，不提前填写本轮通过。只有题目核对证明答案错误，才能写输出错误。

## 覆盖与复用
库行27复用15；28和35共用attention.denominator_proxy，明确为效果代理。其余灰行沿用B.2状态；本次不扩充资格或改产品。

## rc1 标签
blue-b3-text-20261206-rc1

## 发行提交
01a85efd318a25a05c5db68ddf708a92920acf2e

## c22 源码提交
cf6dc0ace9641661fad41982645acf390dadb2ca

## 源码清单 SHA256
72c1ace85d02c1f0ca25a9683b77d6e98fa925ff3e7cef0182a9cdab6b26f458

## 产品 ZIP SHA256
a2462170b2a73f9eebb02591f51bb2739669409a7b81cb8659b31b5eb99c790a

## 全配置补充 ZIP SHA256
56cfa6608f14c6d1d00d525d20ab110e2411cc7de72ff9475f9eee207006bb85

## KIT 路径
/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/deliveries/rc1-allprofiles-20261206/kit

## 证据来源
冻结rc1内w20/c21、w21/c22原件；补充包w23–w25等各profile原件。逐项路径与SHA见配套报告来源表；c21项沿用包内c21→c22迁移记录。qualification_granted=false，不将截图候选写成正式资格。

## 日志口径
slog、DP本轮未采集；BMC硬件告警不作为本次计算注入判据，按不适用/实际采集记录填写。未采集不能写“未产生”。npu-smi是现场环境图，不单独证明注入成功。

## 命令验证
已在本地和124内部服务器完成CPU模拟验证：33项、198次手工推理请求、18次视觉缓存重置。原始请求字节、接口、4→8顺序、Bash/jq回放、拒绝覆盖和恢复不一致负例通过；与冻结工具的请求语义一致（request_id除外）。未启动推理服务，不代表本轮NPU截图已完成。

## 报告
B3-计算故障注入测试报告-草稿.md按灵衢结构整理；保留历史证据和本轮截图结果的区别。尚未截图的位置用待填写，不补造硬件信息。
