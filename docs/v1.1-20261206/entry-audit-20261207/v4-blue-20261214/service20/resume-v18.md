# 跨会话接续

## 2026-12-25 · §4.4 dev239 / 2503 统一候选离库验收

[本次索引](unified-dev239-2503-index.json) · [本地 ZIP](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225-a14f28f36fac.zip) · [总说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225/README.md) · [精准机理](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225/PRECISION.md) · [通用现象](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225/EFFECTS.md) · [41 行](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225/scope-41.csv) · [33 操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/DemonCAT-dev239-2503-yellow-review-20261225/operations-33.csv)

- 在 dev238 精准产品上合入 dev237 现象模块。产品 `183db0670`、构建工具 `a8674afc2`、验收 `e78b0abf8`。版本 `0.5.0.dev2026122503`，保留 2502、R4、dev237 和原有实测证据。ZIP SHA256 `a14f28f36face50013b93abe5641d4ba7f2f2c20e2f9494028b77536a1200493`，wheel SHA256 `e9b8c7746325ce0f5234b36c3d75e6c3e24e11b2191cc315e235e2a464ab0e0d`。
- 一份 wheel 提供两个隔离模式。按环境统一分派 `dcat list`、`dcat "list fault"` 和 `dcat list fault`。显式现象列表和注册表保留原隔离条件。按源提交检查相对导入，单独漏装 effect_target、effect_channels 或 effect_transfer 都拒绝。MRv2 有限值扰动按实际目标入口核对，连接器缺观测记未知，保留同代停注与在途卸载保护。第三模型投影和归一化只获合成结构 CPU 证据。
- 265 项定向 CPU 检查通过，零跳过。旧预热夹具缺 TP_HEAD 已修，修正后同一 wheel 的 55 项启动和角色检查通过。两次构建相同，核 591 项 RECORD、80 个 HOST 模块。最终 ZIP 52 文件再解压，在新环境复核模型、客户端、4096/8192 启动参数、导出、五份样例及卸载。远端写失败和仅重试样例均按预期返回 3，未计有效读回。Windows PyTorch CPU 在导出前提示 VC++ 运行库缺失，已另核 JSON 和文件摘要。双向回退复核通过，回退 dev238 必须同时恢复原配置，旧端不接受 `scope=body`。
- Qwen4 四成员静态声明 28 行、33 操作，两个入口各 99 动作。2/21 联合只读，11 行未开放。R3 的 29 项和 qprod238h 的 4 项仅作跨版历史。上个单 TP2 窗 8 个周期已完成并释放。2503 无设备运行，没有签发现场资格或对外发布。后续按 §2.3 等独立授权验证同版两组 TP2、EP4 真实读者、恢复和现场 ELF，Muse 原助手 DFlash 5 与 Mooncake 联合实测独立留项。无自动续窗。

## 2026-12-25 · §4.4 R4 单 TP2 增量实测完成，qprod238h 已释放

[qprod238h 索引](qprod238h-index.json) · [逐秩复核](qprod238h-review.json) · [离线拒绝对照](qprod238h-negative.json) · [结果说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-R4-single-TP2-20261225/README.md) · [41 行](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-R4-single-TP2-20261225/scope-41.csv) · [33 操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-R4-single-TP2-20261225/operations-33.csv) · [蓝区证据包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-R4-single-TP2-20261225-6aeea56eb33c.zip) SHA256 `6aeea56eb33c5d63e660cd45b970295bd0245af3846447b1511860cd138a8b0a`。仅本地留证，未对外发布。

按用户授权在 124 卡 2、5 上复核并手工开窗。冻结 R4（dev230）原生支持的该组入口限定双 TP2。沿用同一词表适配器，在独立增量 dev238 / 0.5.0.dev2026122501 增加单引擎 TP2 专用入口 q4-tp-head。产品 353d5f196，封窗工具 0120c78e7，回放 5f09d6486，wheel SHA256 `db2857fa74d4526afe75439050cc7e1ad67363909ccc6e1a8bd8225f2a3b119b`。实测 Qwen4、API1、DP1×TP2、EP 关、eager、MRv2、前缀缓存、异步调度、并发容量 8、单步上限 8192。无外置模型清单。原件 SHA256 `da74f551d88037072cd3eba855b42aa3abb2afc7c0df32c4955e51ff53d9c738`。09:32:25 至 09:45:44 守卫正常结束，启动绑核警告留在日志。09:46:07 试绑端口返回占用，随后未见监听，09:46:39 复核容器、进程、锁和 19729 均释放，两卡健康空闲。未抢卡、未重启、无续窗。

12、19、23、39 依次 dcat、dcatpfi-registry，8/8 持续实收与状态恢复。每轮 1、1、2、3 四波，两秩各 28 个有效采样位置，224 个业务位置。每轮只对首次有效调用保存发送及两侧实际采样列摘要。第 12 行 rank 0 还原 12 KiB，另一秩应零写入。第 19 行各秩两入口分别 19、20 次同调用顺序与交付均有差异。第 23 行 +Inf 在汇聚列 0、124160，仅输出代理。第 39 行完整 K 真实算子输出正无穷，不推断核内首次溢出点。56 组同题短答开启变化 33 组、停注后相同 48 组，差异未定因。累计与效果分开。已过 43 项离线测试、66 个原件副本反例。

冻结 R3 同版 29/33，24/41。冻结 R4 原版未上卡。单组增量 4/33，4/41。跨版本并集 33/33，28/41。第 2、21 行联合只读，其余 11 行未开放。26、28 保持私有残差与首四键分母代理。单卡合成输入下的多行写回、512 键重放及 33–35 审查见[独立证据](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/precision-native-integration/README.md)，不改变服务定级。R3、R4、dev236、dev237 均未改动。

下一项为独立获准的 DP2×TP2/EP4 同版四成员实测。dev238 按原外置清单离线导出，33 名与双入口各 99 动作一致，单组专用选择器混用已拒绝。新实例须重核版本、外置清单、实际成员与许可，按每个 TP 组核 12、19、23、39 分片、实收和全组恢复，再核现场 ELF。当前权限不包含四卡、黄区或整服重启，禁止自动续窗。

## 2026-12-24 · §4.4 两组词表分片与 R4 离线验收

[本地 R4 离线候选](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev230-20261224-r4/Qwen4-precision-dev230-model1-r4-535376adf62a.zip) SHA256 `535376adf62a818d1fde68d7e3ce26a7c3f86bd424c8ae3ef89c5bb79f27543a`。查 [交接索引](precision-r4-offline.json)、[七项进度与阻断](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev230-20261224-r4/blue-review.md)、[41 行](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev230-20261224-r4/scope-41.csv) 和 [33 个操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev230-20261224-r4/operations-33.csv)。本轮未上卡、未发布。产品 497a8e66d，验收 c827a6507，来源复核 5a3284e03。R4 是 dev230 精准 wheel 的独立候选。dev236、dev237 和 R3 原包复核一致。三者不替换，不沿用许可。R3 同版 11 窗 58 周期，24/41 行、29/33 项。R4 同版实机为 0。

离线通过 110 项回归、10 项来源交叉核对。验收端按提交重建 60 文件一致。离库安装及两份旧环境升级、残留双入口拒绝、重装回退通过。Windows 卸载留下空命名空间目录，文件为零。4096/8192 两档静态核对，dcat 与注册表各 99 个动作。33 个操作映射 9 协议与 195 个函数片段，均作来源索引。第 24 行显式 repeat_counter，完整 KV 为第 40 行默认，旧单 K 不在本次导出。第 2、21 行启动时只读，单核清单、代际与全员身份，不进入可执行表。11 行未开放。

12/19/23/39 按同一外置清单，客户端 CPU 四成员双入口八周期，两组分片、采样实收、同代恢复和拒绝反例已核。另按配置 248320×2048 合成 BF16 分片串行检查，12 每组一名属主原址还原 12 KiB，19 两组均有同次次序和交付差异，23 传播到列 0、124160，39 每份 485 MiB，少一字节和非全有效输入拒绝。现场看实际布局、算子和预算。26/28 分列私有残差和首四有效键分母代理，R3 的 480 份只有 5–39 键。视觉 R3 共 52 次调用，56 次实际图像读取，保留 16 操作数截尾、17 普通卷积补边和 20 同图像段边界。R4 支持抽样与调用计数拆分，未追授历史资格。

下一项为获准的单 API 双引擎、两个真实 TP2 组与 EP4。先确认版本、许可、成员、分片和启动，再按第 12、19、23、39 行依次核两入口，不能将 R4 采样倒算为 R3。实际 ELF、完整型号、控制面清理与恢复均未放行。124 仅授权卡 2、5，qprod228ka 后已释放，未新增设备请求、守卫或自动续窗。

## 2026-12-24 · R3 蓝区同版 29/33，双卡窗口全部释放

[qprod228ka 索引](qprod228ka-index.json) 与 [原件复核](qprod228ka-review.json) 对应原件 SHA256 `becd5bd21ee1577653ef05a021fb8f622f6106598194bb4c133ce60154aac3d3`。16 卷积、17 空间补边、32 输入量化、20 图内前驱使用同一 R3 实例，每项分别走 dcat 与蓝区注册表。8 轮状态审计通过，三波各 2、2、3 幅，合计 56 次图像读取。首波对照开启不同 14/16、停注后相同 16/16。图内前驱两种入口各 7 对，逐波计数及读者已核，原件无逐对偏移样例。19:35:15 守卫结束，19:35:42 已核容器、锁、端口及 124 卡 2、5 释放。无续窗。

[41 行进度](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-blue-progress/scope-41.csv) · [33 操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-blue-progress/operations-33.csv) · [本地增量包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-R3-blue-progress-bc7bd04bee2f.zip) SHA256 `bc7bd04bee2fbb993a460738176dd3d93f740bcbbd3cf9296a01053e896c2471`。11 个有效窗口，58 个周期。同版 29/33 个操作，按主归属为 24/41 行已完成声明范围的双入口实测。12、19、23、39 仅四成员 CPU，尚需两组真实 TP2。2、21 按原联合只读，11 行未开放，未取得真实黄区设备或 ELF 资格。未改变 R3 或另行发布。通用 dev237 已独立交付，等用户侧 Muse DFlash 复验。

## 2026-12-24 · qprod228ja 已释放，视觉接续

R3 原制品从 qprod228j 未注入的断点继续，输入清单不变。[qprod228ja 索引](qprod228ja-index.json) 与 [双入口复核](qprod228ja-review.json) 对应原件 SHA256 `15446d29fa65bf80a72f707519ab619690a25c20a13803182720db0cea26fdf3`。API1、DP2×TP1/EP2，各秩 10/10 目标有读者。26、28 均为代理，按 dcat、蓝区注册表顺序，开启差异 5/6、5/6 和 2/6、2/6，停注后相同 5/6、6/6 和 5/6、5/6。状态恢复 4/4，文本一致 21/24，未归因。19:19:08 守卫结束，复查确认两卡健康无计算、端口释放、队列锁可用。蓝区进度增至 25/33。

视觉 qprod228ka 经单独复查后于 19:22:09 开始，沿用同版级别与原有顺序，运行中不计入完成。词表 12/19/23/39 的 R3 分片与采样输入补充核对使用两组四成员 CPU，8 轮共 576 个组步，2,304 次发送分片与采样入口逐字节比对通过，32 份单侧错列副本被独立核对器检出。仅作离线补充，仍需两个真实 TP2 组。

## 2026-12-24 · dev237 独立交付与 R3 精准实测恢复

已按用户授权创建独立根提交 [dc274eef0](https://github.com/spike677/vllm_ascend_op_fi/commit/dc274eef0f3c5ab8eefb16c8307c0729f61184c5)，分支 `codex/yellow-effects-dev237-han-tp2` 仅含原 ZIP、README.md、Muse-DFlash.md 和 SHA256SUMS。四件均经固定提交回下载，比对摘要一致。[安装包](https://raw.githubusercontent.com/spike677/vllm_ascend_op_fi/dc274eef0f3c5ab8eefb16c8307c0729f61184c5/Effects-Han-dev237-TP2-20261224-b612b4570f27.zip) SHA256 `b612b4570f27ae3420275c5c6568bf624c79421a1f5152d334afad9918c5ef0a`，共 35 个条目。dev236 仍为 5094a2fd152e26c31dd541b67935c70a084708fb。[交付记录](effects-han-dev237-delivery.json) 接续 18:48 本地封包记录，未改原件。[Muse 复验任务单](https://github.com/spike677/vllm_ascend_op_fi/blob/dc274eef0f3c5ab8eefb16c8307c0729f61184c5/Muse-DFlash.md) 交用户侧执行。等待反馈，暂缓调参，本机未操作黄区。

解除精准 41 条暂停，R3 原验收范围和设备守卫保持。先接 qprod228j 未注入的 26、28，两入口完成后再核视觉，四项需两组 TP2 的不按双卡替代。联合持久写入仍只读，11 行未开放状态不变。独占与资源每窗重新确认，禁止自动续窗。

## 2026-12-24 · dev237 生僻字补试和 UTF-8 边界验证完成

本地增量候选为外层工作树 `outputs/Effects-Han-dev237-TP2-20261224-b612b4570f27.zip`，SHA256 `b612b4570f27ae3420275c5c6568bf624c79421a1f5152d334afad9918c5ef0a`。索引见 `effects-han-dev237.json`。通用产品 297fe1c6b，wheel 0.5.0.dev2026122407 的 SHA256 为 `51da314af3ac885a8d6b675e460beb8b0cf62834281fb8b8de1ec80f70dc4d52`，上卡工具 3c8a7bbcb，离线核验 ae7bc8206。dev236 原包 05c0d8ee9fb4 复核未变，保留 GitHub 5094a2fd152e26c31dd541b67935c70a084708fb。未上传本次候选，未改现场。

- `effect.rare_char` 默认单词元优先，满足历史与长度条件后才补双词元。已增强而未选中时，用实际保留序列核准一次额外单词元尝试，拒绝的草稿不推进历史。自然半字禁止新开汉字及异文，有归属的合法续写保留。高档 MRv2 加分上限 22，原生掩码、停止、草稿与最终文本均未改写。旧 3168 处边界复核中挡住 5 个断字点、另 376 个完整起字不误拦。已核掩码、自然前缀及 62 分差反例。
- 蓝区 qfx237a 单窗，124 的 2、5 卡，Qwen4 W4A8 MRv2 eager、TP2 DP1 MTP1。dcat 和注册表各跑生僻字、假名、韩文、西里尔字母。8 周期、56 次控制均核齐双秩，288 份正式响应，预热 4 份不计。按 TP 复制去重，4403 个有效草稿中接受 1813，拒绝 2590。8 次同代停注、卸载及新请求后复查通过。停注后清单内 96 组与基线逐词元一致 0 组，两入口间 48 组同参基线也无完全一致，未对精确输出作恢复判定。实机退出码 0，容器、端口、双锁已释放，退窗核实两卡健康且空闲。归档 SHA256 `400c6ccbce87ddad66e2232ecb3431b7b7baaaa98742b9e17e9e44b850c498c0`。
- 22 组短答沿用 dev236 题目、种子和采样参数，均出现完整候选字。单词元字 183→344、双词元字 198→77，独立字种 137→97，替换符 5→0，最长连字 9→5，长度上限处的未完字节 2→3。新增 8 组 256 词元长答，单词元字 1188、双词元字 161，无替换符与未完字节，最长连出 8 个“鑫”。均为文本观察。短长合计额外补试 3 次改分、3 次选中。异文三项开启各 18/22 可见。全 18414 个已交付位置与增量字节解码边界相符。三处未完末位在离线相容回执下均无改分标记，未声称逐题归因。
- 离线首错 `TP_LOGICAL_USAGE` 已归档。旧验收把长答全部计为随机，末个混合区间错分为 192 与 1216。按已核对请求温度修正，两入口各为 704 与 704。原件、wheel、原生裁剪上界与组核验不变。安装后 CPU 142 项、四栈方法回放、独立解压安装、八周期复算与卸载通过。DFlash 仅 CPU，Muse TP4 与外部 KV、真实 ELF 仍待确认后复验。精准 41 条保持原断点，未排新窗或自动续窗。

## 2026-12-24 · 通用现象 dev236 汉字与三种异文实测封包

通用现象 dev236 已在蓝区完成，精准 41 项仍按原顺序暂停于 R3 的 23/33，不补开 26/28。产品 1f906ac19、设备工具 1a85b4a4b、离线复核 be7673ad9。wheel 0.5.0.dev2026122406，SHA256 88c2e0d58dac742a2495a3633f2e52be9674b877cb9d6e5b13b07d063f7fd8e8。外层 outputs/Effects-Han-dev236-TP2-20261224-05c0d8ee9fb4.zip 的 SHA256 为 05c0d8ee9fb45284adcfeee86295046d9d849e73eb729b69a69130926cc32949。详见 [本次实测索引](effects-han-dev236.json)。原 dev235 和 R3 保持不变。本线程未推送 GitHub，独立交付线按最终 ZIP 做上传及回下载比对。

生僻字从现有 Unihan 17.0 总笔画首值至少 18 的基本汉字去常用字形，2810 字初筛。按实际分词器 6 种中文追加上下文、保护 ID 和边界取可逆的一或两词元。无固定候选兜底，不声称语料学低频。MRv2 仅在主模型 apply_sampling_params 前改目标 logits 私有副本。续写须核前缀实际增强与返回、槽位代次、请求、位置及后续输入。轮内草稿只作条件历史，拒绝后缀不提交。保留原生采样与上限、停止保护和三类独立异文。安装后 136 项 CPU、四套参考栈源码回放与三种词表检查通过。qfx236a 在无卡预检发现仅有 tiktoken.model，改验收工具为原生 tokenizer，产品未变。

qfx236b 用 124 卡 2、5 单实例 Qwen4 W4A8、MRv2 TP2 DP1 MTP1，dcat 和注册表各四轮，4 个中文开放题，贪心 0 和随机 0.85。264 份响应，56 次控制均双秩确认，8 次停注后查询两次，pending 为 0，包装卸载且计数未增长。有效草稿 2971，接受 1179，拒绝 1792。停注与基线逐词相同 0/88，两入口基线之间 0/44，不能凭输出差异定性。正常退出，容器已移除，端口和两锁释放，两卡健康、无占用。原件 SHA256 4649f2c211d220072ac7530d0fb5e9ffbb5a7764047a0367738648534a132aa0。不自动续窗。

Qwen4 实际池为单 59、双 2624。基线、开启与停注后各 22 份共见 0 / 381 / 1 个候选字。开启词元及可见文字双核为单 183 和双 198，22/22 均见两类，三级表 23 次。TP 去重后增强选中单 160、前缀 146、后缀 145，未按可见字数判直接改分。开启均到 48 词元上限，有 5 处中间替换符、1 次末位匹配候选前缀和“氍”连出 9 次，停注后 1 个“蘸”。日文假名、韩文、西里尔字母满足正文对照规则各为 18/22、20/22、16/22。离库复核将正文原报告与额外字符合计分开，核对同一 ZIP、双入口和原始回执、正反例、卸载。Muse TP4 DFlash、原连接器真实读回、黄区 ELF 和逐词提交归因仍待复核。

## 2026-12-24 · dev235 通用现象线性投机解码与实测收尾

精准机理仍停在 R3 蓝区 23/33 个操作双入口，26/28 未重试，视觉和两组 TP2 后续范围保留。没有排队、自动续窗或黄区操作。原 dev234、dev229、R3 不变。

通用现象 dev235 产品 874509a4e、上卡工具 70f3315ae、最终离线工具 089508d11。版本 0.5.0.dev2026122405，wheel SHA256 7db89d9dc6925acc9f344cc4a2ed1febde84bfcd37bf6dbe05cf9a1f6f6dff2a。沿用 Worker Extension 和 dcat。两个入口均取消按投机方法名硬拒。MRv2 核实际线性验证、主模型实参、位置、草稿有效前缀、分块、TP 持有者和原生返回，只改主模型分数的私有副本。候选数来自运行配置。无真实验证时保持 unverified。NaN 独立。127 项安装后 CPU 通过，四镜像归档原方法另有 128 组线性和 32 组普通及 DFlash 回放，EAGLE、EAGLE3 与本版 DFlash 真权重待验。

qfx235m 使用 124 卡 2、5 原镜像 Qwen4 W4A8 TP2 DP1 单 API MRv2 eager 异步 MTP1。复读、乱码、生僻字、输出退化各一轮 dcat 及注册表。八轮 56 份命令均两秩确认，停注、读回和新请求后计数不再增长。88 组同题共 264 份完成响应，另有 4 份预热。按 TP 去重，1687 个草稿接受 391、拒绝 1296，验证后的有效返回前缀中 1536 个位置改分。离线首错 TP_RETURN_BOUNDS，按已核原栈异步深度和真实调用结束标记复核通过。Runner 2166 个返回位置，API 实际 2112 个，不推断逐词提交。停注后 3/88 与原基线逐词相同，两入口同参基线互比 0/44 相同，保留输出波动，未归因。16:13:39 守卫结束，16:15 核实测试容器、端口和锁释放，卡 2、5 均健康无计算占用。原件 SHA256 d4178013d180c4024692f07572a76804042e2f26c97cc8840b5270749a1c0a32。

独立复验包 outputs/Effects-linear-dev235-TP2-20261224-819177eeb864.zip，SHA256 819177eeb8649ed46f208a6369b73264fc73f19f1ab18d94d69e1b4563cdb80f。包内工具离库安装后复核 8 轮原始独立回执及 4 个样例，卸载通过。见 effects-linear-dev235.json。未对外发布。后续需匹配真实 EAGLE/EAGLE3、DFlash、现场成员与运行参数，未获得相应部署资格。保留本次手工窗口边界，未经新安排不启动服务。

## 2026-12-24 · 路由归档与精准机理暂停

qprod228gb 双入口第 7、13 行四轮各 38 步、40 层，每轮 465920 条有效路由。两入口首层同题同源比较中，101 个位置有 99 个成员变化、2 个仅次序变化。第 7 行两入口抑制 29552 / 29625 个贡献。开启输出 54/56 不同，清理后 44/56 相同，状态与文本分别判定。原件 451738950 字节，SHA256 40e9643be2cf9e5be6a924b00d3fe63239f9d66e5ecab64f718ecd5235a06e5f。索引见 qprod228gb-index.json、qprod228gb-review.json 和 precision-dev228-progress.json。R3 蓝区同版已收 23/33 个操作双入口 46 周期，离线进度包 Qwen4-R3-blue-progress-800a4cee51a2.zip。

qprod228j 14:48:17 等待健康时触发 CARD_CONFLICT / IMAGE_WINDOW_HOLD，尚未授权和注入。14:48:23 退出，14:52:40 复核自有容器、锁、端口与卡位已释放，见 qprod228j-index.json。按用户新指令暂停精准机理，不再重试 26/28，视觉未开窗，另四项需要双 TP2。保持原顺序、R3 与 dev234 原件。优先通用 effect.* 按主模型真实验证调用适配线性投机链，保留普通路径与独立 NaN。

## 2026-12-24 · 5a 双入口同版复核

qprod228i 于 14:30:25 至 14:43:28 完成六轮并退出 0，容器、端口和锁释放，两卡健康无计算进程。第 7 行 MLP 和第 3 行 SwiGLU 均为两侧各 40 层实收。第 24 行按同请求不同采样位置的计数碰撞核验，三波按秩 dcat 为 (0,1)、(0,1)、(1,1)，注册表为 (0,1)、(1,0)、(1,1)，两入口均有四个请求，明细覆盖完整。无指数噪声声明。两入口三项开启有差异 23/36，清理后与基线相同 32/36，状态恢复单独通过。见 qprod228i-index.json 和 qprod228i-review.json。

进度 21/33，新增 dcat 和注册表按秩读取列、分角色证据，路由两项尚在传输。5b 仅补同版实际读者、恢复与输出对照，不重开以往第 26/28 行的输出差异归因。

## 2026-12-24 · 路由双入口退窗和第 41 行归还

qprod228g2 通过离卡安装，守卫在启动前拒绝含数字的目录后缀，保留 DIRECTORY 原件。qprod228gb 按已核对的同一份输入重新离卡预检，13:40:54 至 14:07:20 完成 7 专家超额和 13 舍入两入口四轮，退出 0，末次两人空闲、pins 为 0、无在途和活动归属。退窗独立查卡位、锁、端口及容器均释放。归档 451738950 字节，SHA256 40e9643be2cf9e5be6a924b00d3fe63239f9d66e5ecab64f718ecd5235a06e5f，单列待回传复核。验收工具 058bf0c96 仅独立比较首层同一冷输入的实际选择器，未用后层或不同前缀猜测换员。

qprod228h 在上窗释放后另行核空闲，14:11:57 至 14:23:53 完成第 41 行两个入口。分入口各引擎绑定且实收 10/10 层，每侧 210 次，尾列读后归还当次新值，状态恢复和退窗核验通过。与各自基线对照，开启 3/12 不同，清理后 10/12 一致。详见 qprod228h-index.json、qprod228h-review.json。R3 累计 18/33，另有两项远端完成待回放。接续同版 5a。

## 2026-12-24 · R3 缓存窗口收口与专家波次配置

qprod228f 已完成 6/6 轮，两个引擎分别核第 14、15、40 行各 10、30、10 个实际读者，分入口每引擎读取 180、540、60 次。开启后与基线不同 19/36，清理后相同 29/36。六轮状态恢复，锁、卡、端口和容器均已释放。见 qprod228f-index.json 与 qprod228f-review.json。同版累计 17/33，离线进度包 Qwen4-R3-blue-progress-1dd53d51a2fd.zip。

qprod228g 首错 IMAGE_ROUTE_DELTA_WAVES。生成路由窗口时只换了 exercise，缺少原定的四波请求声明，未用设备。见 qprod228g-index.json。qprod228g2 只补 route_waves，按验收工具的既有 plan 和样例校验，不改 R3 wheel、模型清单或注入范围。

## 2026-12-24 · 恢复 124 手工窗口，R3 第 6、22、30 行与现象停注增量

- 本轮已获准恢复 124 卡 2、5 的手工复核和隔离实例，替代早间暂停。每窗核实用户授权、两卡健康与归属、设备打开者、锁、端口、磁盘和完整安装。无自动续窗，不停止其他作业，不操作黄区、重启、复位、发布或扩围持久写入。
- 启动保护见 4cf5a065f。窗口暂停标记在创建进程前、健康轮询中、健康返回、授权前、预热及业务发送前均须检查。停注和自有进程退出保留。9 项回归通过。qprod228d 原始冲突与 get_arch 首错均保留，因果未定。
- [qprod228e 归档索引](qprod228e-index.json) 和 [原件复核](qprod228e-review.json) 已登记。R3 原 wheel 和清单，DP2×TP1/EP2，12:55:58 至 13:13:36。两个入口 8/8 完成，已独立核锁、端口、容器和设备释放。第 6 行 dcat 与注册表分别由引擎 0 和 1 的 10 层命中，未合并为每次双侧命中。第 22 和 30 双方向均核两侧 10 层。开启输出 22/46 变化，清理后 45/46 相同，状态恢复均通过。R3 累计 14/33。下一窗 14、15、40 依原顺序先预热再授权。活动状态以 queue-state.json 为准。
- [现象 dev234 离线索引](effects-muse-dev234.json) 记录独立产品 e9b2e48ce、验收 1600b13fb。dev233 在只返回首组的三档串行试验中保住凭据后无法换档。dev234 允许独占测试器核实完整日志和读回后，仅确认匹配的原代原停注凭据。CLI 的首组回执仍为未全组确认，普通离线回放只读。未送达准备的取消须同启动身份、原状态和未挂载，旧负回执不得建议重启。默认全程、可选正文、普通标点复读及强度上限保持。仅完整协议标记增加首位保护。两次构建一致，115 项 CPU、四套归档方法对照、离库装卸通过。未验证 87 或实际远端 KV。保留 dev232 和 R3 成品。
- 视觉复核 0860248d2 按每波图片和补丁增量约束可配对数，若留有分段则核同图前驱。单补丁不计供体。5 项 CPU 通过。旧回放的 3 份变更夹具保留原 Git 文件和原 SHA，历史资格不变。

## 2026-12-24 · dev232 公开回答与精准 R3 回执核对增量

- **124 保持 USER_PAUSED**。无设备窗、无排队，不查卡、不预检、不占卡、不自动恢复。qprod228d 此前已退窗，保留 CARD_CONFLICT 与模型配置 get_arch 返回 NULL 的原始记录，二者关系未定。只用本机 CPU，未接触黄区。
- [离线验收索引](offline-dev232-r3-20261224.json) · [补充包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dev232-R3-offline-delta-20261224-c7d22615ac47.zip) · [说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dev232-R3-offline-delta-20261224/README.md)。工具提交 `68b6f65e4` 和 `227afc6f9`。dev232、R3、dev230 原包均复核摘要，未替换产品或验收客户端。
- 通用现象仍为 `0.5.0.dev2026122402`。普通标点可复读，默认全程，正文定向可选。基线与开启、基线与停注后按独立有效请求分别核对。空白对空白不记相同。5 项定向测试通过，原样例结论不变。新合成样例中，开启后候选 2/3，停注后可见文本相同 3/4。只据全组停写和安全卸载回执判 clean，Mooncake 单列，无新增在线统计。
- 精准 R3 安装包配合修订验收源码通过 19 项测试。第 6、22、30 行共四个操作经两个进程内入口完成 8 个 CPU 周期，使用四个模拟成员和三个模拟绑定目标。两版验收程序对照中，旧版接受全部 28 个构造样本，修订版接受 4 个合法边界，拒绝 24 个异常。单独搭配 dev230 的新验收程序通过 11 项测试，含晚触发及读者失败。不同版本的测试有重叠，不相加为现场进度。
- [R3 实测账](precision-dev228-progress.json) 仍为 10/33。离线增量已核，真实生成效果、Mooncake 读回与同请求 DFlash、精准余下 23 个操作以及黄区四卡及 ELF 仍缺实机证据。只在用户明确恢复后按原流程手工续接第 6、22、30 行。2/21 联合只读。发现硬件、环境或身份差异应独立记录，本次未批准新窗口或更换制品。

## 2026-12-24 · dev232 普通生成与正文可选，124 持续暂停

- **USER_PAUSED**，无活动窗口，无排队。继续禁止查卡、设备预检、上卡及自动恢复。qprod228d 已退窗。精准 R3 仍为 10/33，剩余 23 项。只允许本地 CPU，本次未接触 87、未清共享缓存、无重启、无发布。
- [dev232 离线包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Muse-dev232-CPU-20261224-f9d7e9114507.zip) · [同版核对索引](effects-muse-dev232.json)。产品 `0fd68f576`，工具 `7ffb9b9ab`，版本 `0.5.0.dev2026122402`。ZIP SHA256 `f9d7e9114507707219cf4db05201a8e8727b1963bdb96a15cb74cacb97c111a4`。dev226、dev229、dev231 及精准 R3 原包摘要已复核。
- **本节更新 dev231 的默认通道和标点处理。** 普通生成默认 generation。按效果显式选 body 才限定目标为已确认正文。保留原生采样和强度上限。复读允许普通标点及换行，单词元解码为空或包含替换符时不增强该片段。异文按实际汉字段和候选能力处理，可使用仅限续写的池。
- 110 项安装后 CPU 回归通过。四套源码合成回放 360 项，逐项两条 Runner 路径一致。三个存档分词器保留顿号，4 个残片位置跳过。独立环境卸载通过。正文效果直接对照同题基线、开启、停注后的新请求。7 个样例含额外标点循环与空正文。旧联合核对仅供专项和按需排障。
- clean 全组成功只确认停止新增扰动及卸载包装。无法安全卸载可提示 RESTART_REQUIRED，由运维按权限处理，不以在线 clean 为重启清障的先决条件。旧请求、旧缓存与远端复用独立判断。未获现场新实例或实际恢复证据。Mooncake 失败未重发、实际重发仍失败、重发并有效读回已有独立 CPU 对照，远端实读与同请求 DFlash 待验。

## 2026-12-24 · 124 暂停，本地通用现象 dev231

- **10:25:45 起以用户“先不上卡”为准。** USER_PAUSED，无活动窗口。不查卡、不预检、不排队、不续窗、不自动恢复。只使用本地 CPU 和已有记录，保持黄区服务不动。
- [dev231 本地 CPU 验证包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Muse-dev231-CPU-20261224-e09f0c3d8e3f.zip) · [测试和版本索引](effects-muse-dev231.json) · [qprod228d 退窗记录](qprod228d-index.json)。
- 暂停前，R3 在 124 卡 2、5 的 qprod228d 通过起始检查，10:08:04 进入窗口，10:08:55 守卫记录 CARD_CONFLICT。模型配置检查中另见 Triton Ascend get_arch 返回 NULL 和 IMAGE_SERVICE_EXIT，因果未定。注入未开始，0 周期。10:10:15 守卫结束，退窗已核本任务容器、锁和 19729 端口释放，未干预他方。保留 evidence.tar.gz 和首错，不把启动失败计为通过。R3 仍 10/33，余 23 项。仅在用户明确恢复之后才可另行核对资源，按新窗编号从第 6、22、30 行的 4 项接续。
- 独立现象产品 `16a77a652`，工具 `cf61df2b6`。开发版 `0.5.0.dev2026122401` 两次构建相同，安装后 102 项 CPU 回归通过。离库解压、安装、脚本正负例和卸载均已核。ZIP SHA256 为 `e09f0c3d8e3fad2cf214b96071a592a17c286e379f7f3ae4f65ea9504b1d616b`。R3、dev226、dev229 原件摘要未变，无对外发布。
- MRv2 对能确认接收方协议的前缀仅在正文阶段允许有限扰动，分列思考、工具和未知。复读历史扩至最多 32 个有效词元，三级字小池不并入整批二级字，另有三种低密度异文选项。保留强度上限和两入口。旧版仅返回前缀的记录保留现有数字，未关联最终提交时不作正文归因。
- 未新增真机证据。Mooncake 无注入冷写和热读先单列逐键状态、收尾、重试、有效读回、失效与重算。随后才可核实同一请求的 DFlash 验证、实际改分、引擎提交、可见正文和四成员恢复。现场 -800 根因未确证，未触及 87。

## 2026-12-23 · 精准线 dev230 离线差异与 Muse 联合核对

- **124 继续 USER_PAUSED。** 无在途窗口，不查卡、不预检、不上卡、不续窗、不自动恢复。qprod228c 退窗记录仍为最近一次，未启动 qprod228d。原件 R3、dev226 和 Muse dev229 已复核摘要，均未更换。
- [精准线 CPU 报告](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-dev230-CPU-20261223-4b8894f8306b.zip) · [联合核对工具](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Muse-dev229-joint-check-v2-a16f08094190.zip) · [摘要及测试索引](precision-dev230-offline.json)。产品 `497a8e66d`，工具 `e3605768f`，精准只读关联 `f56c291c3`。开发版 `0.5.0.dev2026122305` 在 `.codex-tmp/precision-dev230-cpu`，两次构建一致，仅作本地差异核验。95 项安装后测试、1 项归档对照、3 项只读关联以及 36 项 Muse CPU 测试通过。
- 第 6 行保留首次真实读者的边界映射，第 24 行单列逐请求缺证。词表 12、19、23、39 的短验收按真实 TP 组抽样比对交付，默认关闭。R3 未取得新增设备资格，当前仍为 10/33 个操作，另 23 项已核原有 46 个 CPU 周期。第 2、21 行联合只读，11 行未开放。
- Muse 单独使用 `effect-joint.2` 验证证据。共享失效、重算、重复持有和同位置重放不会被计作联合实收。精准线仅作只读关联。真实远端 KV、同请求 DFlash 及停止后提交、TP4 清理和现场 ELF 均待验。
- 仅在用户明确恢复后重新核实资源与许可。沿用 R3 断点，先 6、22、30 两方向，再缓存、路由、第 41 行和 5a–5c。需要新增读者证明的版本独立记录，不在 R3 窗内热换。

## 2026-12-23 · 124 用户暂停，R3 第 10、31、37 行本窗结束

- **124 禁查、禁预检、禁上卡、禁续窗。** 不自动恢复。qprod228c 在北京时间 17:19:12 守卫结束，卡 2、5、测试容器、端口及锁已核释放。qprod228d 先前仅有无设备预检，未启动模型，不沿用该预检。下次需用户明确恢复，再确认资源、时限、许可与身份。
- [蓝区 R3 增量](precision-dev228-progress.json) · [41 行设备进度](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-blue-progress/scope-41.csv) · [33 个操作及每轮输出](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-blue-progress/operations-33.csv) · [四成员词表模拟](head-dev228-cpu.json)。同版已测 10/33 个操作，尚余 23 个。19 个仍需 DP2×TP1 实机，12、19、23、39 四项须两组真实 TP2。无新增黄区、ELF、重启或联合持久写入资格。
- [窗口索引](qprod228c-index.json) · [双入口实际读者和恢复](qprod228c-review.json)。8/8 通过。第 10 行共享尺度首个共同改码和改尺度命中为第 2 波，B1 仅作对照。三波 B8 按输入摘要复核，dcat 开启不同 7/24、清理相同 16/24，注册表 14/24、18/24。末波专家逐槽明细受限，读者仍有增量。第 31 行本窗为旧倍率。没有把输出差异归为残留或准确率。
- [离线复核与进度包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-R3-blue-progress-377284f26fe5.zip) · SHA256 `377284f26fe597b5c3e3a80d4b71d46418f922dcc274ef76b473d73e56a6616f`。验收工具 `fca64aa25` 核对 R3 余下 23 个操作、两入口共 46 个 CPU 周期。13 个长序列、4 个视觉、2 个路由、4 个词表操作分别走对应协议。实际模型同版仍为 10 个操作、20 个周期。角色模拟不能抵扣真机。第 7、13 行另有[多层计数](precision-dev228-route-layer.json)及[同服务切换](precision-dev228-route-entries.json)。[第 6 行晚触发对照](precision-dev228-long.json)缺明细，不计正例。
- 精准线的[三项只读工作](precision-observation-cpu.json)在产品 `dc7c34361`、验收 `9845d26b2`，与原有 R3 `80633f0a7` 分开。保留 R3、dev226、dev229。等用户明确恢复 124 后重新核资源，按原顺序先第 6、22、30 行正负方向，再缓存、路由、第 41 行和 5a–5c。没有排定窗口或自动恢复。

## 2026-12-23 · Muse 复验候选交接，R3 回到原队列

- [Muse 独立候选](muse-dev229-index.json)及[本机 ZIP](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Muse-effects-dev229-20261223.zip)。0.5.0.dev2026122304，保留 dev226、R3，未操作 87。蓝区离库逐字节核 585 文件、81 项 CPU、四镜像 32 组方法对照。TP4 偏载、停写、在途和同代重试为模拟。联合配置仍需现场按同请求核远端交付、DFlash 验证、引擎提交、正文与冷热恢复。
- R3 qprod228c 在北京时间 16:51:26 专用窗开始，按第 10 行两种语义、第 31 行倍率、第 37 行顺序。卡 2、5 均健康无计算进程，锁和端口可用，归属与磁盘已复核。以 [当前状态](queue-state.json) 的 active、release 和各窗索引为准，勿重复启动。

## 2026-12-23 · R3 qprod228b 已释放，先交 Muse 复验包

- [同版增量与剩余 27 项](qprod228b-index.json)及[原件复核](qprod228b-review.json)。124 卡 2、5 的 DP2×TP1/EP2 专用窗已退出，两入口 9→18→20→11 共 8 轮状态恢复通过。第 18 行 dcat 清理后 5/6 与原输出一致，按既定口径保留差异。第 9、11 行融合 W2 浮点源未暴露。累计 R3 同版 6/33，不外推四卡或现场 ELF。
- 当前优先交付 Muse 1.5 通用现象独立复验包。蓝区复用四镜像方法，目标为 MRv2、DFlash 5 和实际 Mooncake。87 不操作，原参数和同请求外部读回、验证、提交、正文、清理待现场。随后按 §2.3 复查 124，先 q4-bound-quant-v2。冻结 R3 与 dev226 不动。

## 2026-12-23 · 通用现象兼容补充，§4.4 原队列不变

[核对索引](effects-muse-compat-dev226.json) · [四镜像及 87 回显原包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Muse-A2-A3-124-with-87-review.zip) · [R3 主线](precision-model-check-dev228.json)

- 现有队列最后一窗 qprod228t 已释放，未新增占用。继续 Qwen4 原版 41 条，同版双入口上卡为 31-B 和 38，四成员和现场两组 TP SUM 等缺证不变。冻结 dev226、R3 原包均复核。124 旁路 15:12 北京时间记录 /home 余约 12.7 GiB，后续实测前需复核，旧余额不作开窗依据。
- 87 原环境保留 BF16 主模型与助手、DFlash 5 和 Mooncake。双关时四项清理通过仅据用户转述。重复 33/48、生僻字 19/48 改分，正文均未变。乱码 64/64 改分且有可见例，退化 45/64 改分且回答有变化，正确率未核。请求参数、实际选中及逐步分差未取得。未连接 87。
- 现象兼容项下一步核同一步普通或带草稿分派，补目标分数、拒绝回退和已提交历史的配对。保持现有拒绝条件，独立验证 Mooncake 冷热和两项同开。已补验收侧 TP4 计数与正文摘要，尚无 87 原配置或 A3 硬件的独立实证。

## 2026-12-23 · §4.4 R3 四成员补证与三组适配对照

[同版补充索引](precision-model-check-dev228.json) · [完整报告](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/precision-model-check-dev228/README.md) · [前次交接](precision-handoff-dev228-r3.json)

- R3 原 ZIP 和 22 份校验项均未变。原四成员模拟 19 个操作，本轮仅补其余 14 个。8 个投影操作用外置清单完成四成员 CPU 启停与验收回放，另 2 个专家操作验证 AllGather 及回传，4 个视觉操作核单成员图像读者、原址恢复和输出。三种模拟各自保留边界。33 名中同版双入口实机仍为 31-B、38，其他 31 名尚无同版设备结论。2/21 联合只读，11 行未开放。
- 夹具将内置投影摘要用于外置会话，触发 PROJECTION_EVENT_COMBINED_SELECTION。已让模拟 Worker 和验收使用实际声明的摘要。未改产品、许可、真实消费者或恢复检查。工具 7c67553ac 和夹具 15f5722cc 合计针对性测试去重 129 项。独立补证 ZIP 摘要 1d191e892bfa230d792338208083abd51dd626b8443ed593fa228c8d297b1dca。
- 新 Qwen4 回执对应主干新增 W8 共 190 项，草稿 776 项。6 个共享分片须只读，交接所报共盘约余 6.14 GiB，任何后续窗口均重核预算。未读取远端新分片。Muse 52 层 RTN 描述、分片键和读者次序完成静态与 CPU 核对。公开 V4.1 1214 完成五类投影十六成员模拟。三组均未获新的设备许可。
- 下一步保持原 41 条验收顺序，优先 Qwen4 原版的真实四成员、双 TP 组及 ELF 差异。新镜像待独立窗口条件满足，先核目标元数据、启动分派和无投机基线。保留 31-B 与 W13 回移对照。未启新窗、未占 124、未切换旧镜像、未发布。最近服务窗仍为 qprod228t，已退窗。


## 2026-12-23 · §4.4 Qwen4 R3 实机差异与退窗

[七项交接与反例](precision-handoff-dev228-r3.json) · [同版核验索引](precision-blue-dev228-r3.json) · [离库与回退](precision-offline-dev228-r3.json) · [31-B 外置双引擎](qprod228a-index.json) · [第 38 行单组 TP2](qprod228t-index.json) · [首错原件索引](qprod227a-review.json)

- 用户恢复 124 卡 2/5 的复查与有界实测。覆盖前文 USER_PAUSED 和等待 31-B 复采的旧状态。qprod225bfix31 已独立退窗。每窗复核健康、归属、端口、锁和磁盘。无自动续窗或自动重试，无黄区操作、持久联合写入、重启或发布。
- qprod227a 的 QSA 单分支已实收，dcat 在 query 与 clean 展示时误取 expert_reads。核了实际停止、历史回收与两边空闲后才另开新窗。完整周期记 0。产品 80633f0a7 修正展示，旧制品和首错保留。合并 8 项声明与原 7 项测量子集按执行计划分别校验。投影回放对 31-B 单独核主读者、健康索引和历史释放。
- qprod228a 单 API、DP2×TP1/EP2。使用 R3 的 wheel 和外置声明。两入口各 12 请求分到两个引擎各 6，分别命中 10 个合格 QSA 层。每轮 408 个有效位置共 4080 个层位置，dcat 和注册表分别改值 3915 和 3908，等值 45 和 52，无供体各 120，无效各 0。跨步 360 个位置中分别 355 和 352 个改值。索引对照无误改，原尺度历史已释放，缓存及两引擎清理通过。首波开启各 2/3 输出变化，清理后各 2/3 逐词相同，首题差异未定因。本轮无新增 msProbe，旧 F36、31-A、31-C 继续分列。
- qprod228t 使用同一 wheel，单 API、DP1×TP2 蓝区专项，未使用四成员外置清单。第 38 行第 3 层 o_proj 与 combine_and_mix 读者，dcat 两秩各 68 步、注册表两秩各 67 步，均有 7 个业务请求。前 32 步每轮核 4096 个源样本、2048 个 BF16 SUM 结果。后 36/35 步继续命中、实收并清理，未作全数值复算。未证 Native、INT8 网络传输或多组资格。两轮基线与清理后首波分别 0/1 逐词相同，第 5 个词元开始不同，两轮基线也不同，未定因。CPU 亲和性告警不作性能结论。
- 终检时间依次为北京时间 13:38:25、13:57:47、14:18:42。两次完成窗的归档 SHA256 分别为 `8b0565f26a664b081e804ce7a0998403ba9410ebc9ab349152069f59342787cf` 和 `4ae62b0cf4d299b930af88d113ef12e82e78bd4eb64fd42b53b03a63f454ab94`。两次均已核对退窗。最后复核时 2/5 健康且无计算占用，仅有允许的被动 shell。锁、容器与 19729 均释放。/home 余 42 GiB。

[本地 R3 原包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-20261223-r3/Qwen4-precision-dev228-model1-r3-dd69d956fed6.zip) · [使用说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-20261223-r3/README.md) · [蓝区复核](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-20261223-r3/blue-review.md) · [41 行](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-20261223-r3/scope-41-blue.csv) · [33 操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev228-20261223-r3/operations-33-blue.csv) · [旧环境升级回退](upgrades-dev228.json)

版本 `0.5.0.dev2026122302`，包 SHA256 `dd69d956fed60088364756f867de9858a2da029a5334cb5fd68894133ddf4826`。产品 `80633f0a7`、包内工具 `3ce297a42`、蓝区 TP2 取证工具 `3fb1a94b1`。370 项 CPU 测试通过，外置清单命令按每入口 99 个动作核对，止于授权前。另有四成员角色回放 19 个操作 234 次调用。两套旧扩展均触发双入口残留拒绝，重装、回退与卸载通过。新增文件保存在包外。旧 R2、dev226 现象包、qprod225a 与修复算子复采均保留原归属。

下一项按差异核 Qwen4 的声明部署。28 行静态导出，2/21 只读，11 行未开放。黄区单 API、双引擎、四 Worker、真实 ELF、实际业务中间件、各 TP2 组内分片与恢复未验。其余 31 个公开操作无本版设备通过记录。后续按独占与单窗要求逐项核实，不重跑同一原件，不合并历史资格。

## 2026-12-23 · §4.4 修复算子下的 31-B 独立复采

[复核回执](qprod225bfix31-review.json) · [三组原件](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-31B-TP2-repaired-msProbe-qprod225bfix31.zip) · [上一组原件索引](qprod225a-review.json)

- qprod225bfix31 仍用 dev225 正式 dcat、DP1×TP2。修复算子摘要与 31-C 的完整回移对照一致。核过 27 件内清单和三组 statistics 的 144 文件。逐行张量结果来自独立采集回执。两秩各 10 层 × 43 有效位置，业务按一份计算。主投影 414 改值、6 等值、10 无供体，跨步 70 中 68 改值，索引原值。清除后 430 个位置的主投影输出与基线相同，三组文本均为 `3, 6, 8`。
- W13 预填 240 次未见 −128。排除明确未消费的门控第三输出后，两秩首个 NPU 差异均在 L3 的主投影 `pertoken_scale`。保留全量首差与 96 次 Triton uint64 采集告警，原用户工具未复测。qprod225a 的早期差异仍未定因。两次均不计 dev226 或黄区资格。
- 旁路已释放设备、容器、锁和端口，专项权限用毕。主线继续离线，先补 31-B 在 model.1 实例的独立读边、正式入口及双 TP 组验收。原 F36、31-A、31-C 分开，R2 与现象版不动。

## 2026-12-23 · §4.4 第 31 行独立原生算子案例

[31-C 入库记录](operator-cases.json) · [实测说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/row31c-isolated-p0/README.md) · [原始数据包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-31C-W13-910B4-msProbe-review.zip) · [回移头文件](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/row31c-isolated-p0/msd-fixed.h.txt)

- 工具提交 `3eb47f2c6`。Qwen4 第 31 行新增 W13 原生算子证据。124 的 A2 910B4 单卡合成输入，未加载模型。原版 288 行留档中 254 行尺度与编码同错。完整回移与只补 DataCopy 后向量等待两种对照均为零错行。无 31-C 运行时命令、服务恢复证明或黄区资格。不得把下游 W2 改参、篡改返回值等同于原生竞态。
- 31-B 与 F36、31-A、31-C 各自独立。qprod225a 的 L0 W13 尺度差异早于 L3 首个 31-B 目标，具体归因未定。124 卡 2、5 由旁路独占安排修复算子的 31-B TP2 复采，主线不探卡、不启动服务，保留旧三组原件。收到新证据后按各自制品分别核正常、注入、恢复和真实读边。
- 本地主线对交接包离线复算，72 项测试通过。临时重建验收客户端后试组包，原 28 行 32 个操作、每入口 96 动作不变，未产生新发布包。R2 继续冻结，2、21 联合只读。

## 2026-12-23 · §4.4 精准机理 R2 离线复核

[独立候选包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223-r2/Qwen4-precision-dev226-model1-r2-8e04c0ee687c.zip) · [使用说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223-r2/README.md) · [41 行范围](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223-r2/scope-41.csv) · [32 个操作](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223-r2/operations-32.csv) · [离线复核索引](precision-offline-dev226-r2.json)

- ZIP SHA256 `8e04c0ee687cc44baf796b3d80334ff25b8a5c43e10c0bb27054ac11585a7130`。工具提交 `1434deb6f`，复用产品 `2170d6741` 的 0.5.0.dev2026122211。与原 `ca80adbddc8d` 包的 wheel、模型 JSON、命令、CFE、准备脚本和历史索引逐字节核对相同。原精准包与 dev226 现象包保留。
- 离库安装共 320 项通过。包内客户端再次运行 8 项自检，复验第 19、38 行单组连续三波命中，未重复计入。累计、留存、明确省略、逐波增量、实际读者及清理分列。明细不足只按可见范围回放，不能据累计推断具体值、顺序或另一组已消费。最长模拟 267 步。
- 单 API、DP2×TP2/EP4 静态导出 28 行 32 个操作，dcat 与注册表各 96 个动作。2、21 联合只读，另 11 行未开放。DP2×TP1/EP2 对照为 23 行 27 个操作。历史 9 个 wheel、10 窗、24 行 28 名与同版实测分开。同版精准新增设备结果为零。
- 第 31 行本包只导出历史倍率变体。31-B 复用 dev225 单引擎 TP2 的三组 [statistics](https://github.com/spike677/vllm_ascend_op_fi/tree/codex/row31b-msprobe-tp2-qprod225a)。31-C 单独关联 L0 W13 差异，归因未定，未增加命令或通过数。
- 本次未接触 124。资源复查和第 31 行算子短测由旁路先行，主线不自动开窗。确认资源交接与实际空闲后再按既有规则做同版差异实测。黄区四卡真实分派、现场 ELF、恢复仍待验证。保持持久联合写入、重启和发布边界。

## 2026-12-23 · §4.4 精准机理四成员离线候选

[验收包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223/Qwen4-precision-dev226-model1-ca80adbddc8d.zip) · [使用说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223/README.md) · [41 行](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223/scope-41.csv) · [32 名](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223/operations-32.csv) · [复核记录](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-precision-dev226-20261223/verification.json)

- 本地 ZIP SHA256 `ca80adbddc8d0ee018c0c7997e5ecf96c9f81b061791eb1d86af066bb8b513cd`。唯一产品 `2170d6741`，0.5.0.dev2026122211，工具 `acd95d5cf`。包内 wheel 与 dev226 同源，通用现象冻结件独立保留。历史 dev204、dev215 等文件未替换。
- 外置 Q4 单 API、DP2×TP2/EP4 静态可导出 28 行 32 名。dcat 和注册表各 96 个动作。2、21 只读，未开放的 11 项见清单。DP2×TP1 仅 23 行 27 名。10 窗 9 个旧 wheel 的 24 行 28 名双入口实收按各自制品归档。本版精准设备结果为零。31-B 沿用 qprod225a 单引擎 TP2 的独立 dcat 结果，未列入外置入口。
- 222 项本地测试通过。每层保留前 32 步数值明细，调度记录独立受 96 步和 512 条边限制。四成员每人 10 层，32、33、34 步均实收并通过回放边界校验。单组续到 98 步，另一组空载，报告区分完整回放、明确省略及每波命中。独立调用包内客户端时第 19、38 行仅第一组连续三波命中，均未误报双组消费。启用时仍检查全组授权，关闭时仍核四人同代清理。
- 同版清单与权重元数据逐项核对，独立环境复导命令和 CFE 一致。拒绝旧清单、错摘要、旧任务、错命令和 CFE 篡改。新装、卸载、旧版、升级、回退、移除通过。两种批预算 4096、8192 均要求实参与每个 Worker 一致。GDN 冷启先无许可预热，词表缺标准汇聚时该项不进入候选。具体标识、回执和限制见 precision-offline-dev226.json。
- 等用户另行通知资源恢复。当前不探卡、不开窗。后续按既有授权与拓扑核同版真实消费、读者、恢复和回退。124 双卡无法代验 .84 四成员。黄区真实中间件、调度、SP、EP、两个 TP 组、ELF 和 Native 仍待现场核验。未授权重启、联合持久写入、上黄区或发布。

## 2026-12-23 · 124 已退窗，精准线离线优先

用户要求暂停 124。保持无活动窗口，不探卡、不续窗、不起服务，等待通知。qfx226p 已排空、两秩清理、退出并释放。按原件保留驱动退出 130 与守卫 TRIAL_FAILED。128、256 词元各有两种温度各 8 道同题的三阶段响应。512 词元有基线、注入及两秩清理，缺清后推理，详情见 effects-paired-226.json。后续现象项排后，保留 dev226 已封包字节。

§4.4 接续第 38 行 TP2 长步回放、外置清单下 41 行范围及同制品黄区离库验收。按现有许可边界，保留现场 ELF 与设备待验、联合 2/21 只读等限制。

## 2026-12-23 · dev226 黄区通用现象候选已封包

[交付 ZIP](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-tp2-20261223/Qwen4-effects-dev226-TP2-88ed1cb9e075.zip) · [实测结果](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-tp2-20261223/Qwen4-effects-dev226/live.md) · [安装、启停及回退](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-tp2-20261223/Qwen4-effects-dev226/README.md) · [离库核验](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-tp2-20261223/verified.json) · [蓝区记录](effects-tp2-dev226.json)

ZIP SHA256 `88ed1cb9e075c7f84737cb5bc3a83ebdb59b5e0701466bd658719dfbeec53a8f`。一个 wheel `0.5.0.dev2026122211`，SHA256 `fd9f368b69734d7678fe80052973f1244a305d3ce82beb66723e1c0280c03ee5`。独立分支 `codex/blue-effects-tp2-20261222` 的 `2170d6741`，蓝区运行工具 `87b4b50c2`，复核器 `410187da4`。封包后，本地产品分支 `codex/blue-v11-product-20261221` 已从 `7e8dd85a9` 快进至同一产品提交。已安装 wheel 的 57 项现象测试与 36 项精准入口和第 31-B 条兼容测试分别通过。历史开发模拟器 `legacy_entry` 在构建清单明确列为包外工具，不作现场 ELF 或本候选测试项。按原计划先交付现象版。历史制品保持不变，不变更外部发布、现场或精准机理的验收状态。

124 A2 卡 2、5，真实 Qwen4 W4A8，MRv2，单 API、DP1×TP2。两个独立专用实例仅使用 Worker Extension 和本机开发 RPC。各轮同实例前中后配对，dcat 与注册表分开核验，两秩复制采样只计一份。

- `qfx226t` 四项 high，8 轮 264 份正式响应。开启期间 2,112 行，改分 1,516 行，196 次混合采样调用。完整词元复现 4/88。所有短答均到 24 词元上限，不能按首答差值估计准确率下降。
- `qfx226n` 独立 NaN，2 轮 66 份。每秩 42 次采样调用逐行匹配，逻辑上新增 132 个 NaN。原生统计关闭，采样器判定 verified，原生专项未验。清后完整词元复现 5/22。未另开统计开启窗口。
- 10 轮双成员清理、在途归零、卸载、恢复推理后计数不增长和健康检查均通过。端口和两卡已释放。两组归档远近端 SHA 一致，共 330 份正式响应，预热 8 份另计。封包后重装、五项双入口 show、两套双秩回执和缺员反例、卸载已核。

黄区真实业务镜像、独占本机 RPC 条件、采样分组、正式 ELF、停止词自然命中与清理待现场核验。后续并行处理乱码优化、长文本与其他模型。MRv1 Thinking Budget 目前只做 CPU 对照。现象版不替代精准机理的 41 项验收，无新窗运行。

## 2026-12-22 · 第 31-B 条 Qwen4 TP2 服务采集已复核

[实测索引](qprod225a-review.json) · [三阶段说明与跨步样本](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-31B-TP2-statistics-qprod225a/README.md) · [本机统计总包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-31B-TP2-statistics-qprod225a.zip) SHA256 `57762ba666bca258c38ca21ff58f4656f24ea2ee190bf84f77964dcf34127570`。dev225，124 卡 2、5，单 API 单引擎 DP1×TP2，正式 dcat。三次同参推理，每次 43 个有效位置。两秩各核实全部 10 个共享 QSA 主投影，注入期每秩 414/430 个层位置实收不同的前驱原尺度，含跨步 67/70。索引仍读本次原尺度。三次答案均为 `3, 6, 8`，首词元 logprob 有差异。状态恢复与实际消费通过，未取得可见文本变化或逐位 logits 恢复证据。21:18:34 +08 退出后卡与端口已释放。无活动窗口。

保留 qprod224a 采集自检、224b 展示错误及修复记录。两秩三阶段共 144 份统计原件和独立操作数比对已核，另有 96 条非目标 Triton UINT64 统计缺失。私有操作数独立保管。本机完整交付包已离库解压验过。后续按用户要求将三组 statistics 单独提交 [GitHub 数据分支](https://github.com/spike677/vllm_ascend_op_fi/tree/codex/row31b-msprobe-tp2-qprod225a)，提交 `8460b244ee7eb17f4abc27daba2291e0687ed2f2`。三份实际下载包及 144 个统计文件均已核对，见 [核验记录](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-31B-TP2-statistics-qprod225a-GitHub-verification.json)。私有操作数与产品不在该提交中。历史 F36 及 31-A 分列，不改清单资格。按 §4.4 继续独立机理工作，无须为同一统计再开窗。

[三份候选说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-effects-blue-20261222.md) · [本地验证合集](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/Qwen4-effects-blue-20261222-5b5f55683ac0.zip) SHA256 `5b5f55683ac0c30676baafc571a55e2db0a09f1cc0c1a49ae24f8ab03bb87429`。三个原包逐字节复核，共 13 轮、480 份响应。按用途各用独立环境。未对外发布。

## 2026-12-22 18:43 +08 · dev223 / qfx223a

蓝区 124 的真实 Qwen4 W4A8、MRv2、单 API、DP2×TP1/EP2 上，用 dcat 跑低高档、注册表跑中档，三轮共 144 份响应。两组独立核清理撤销、在途清零与后查计数。三档改分 972/4488、1912/4502、2909/4548，终止保护跳过 2、2、3 个位置。各档短答首答正确均为基线 8/8，开启 7/8、4/8、2/8，清理后 8/8。含长题按每档 16 组人工配对，明确正确转错 0、3、7，正确转未决 2、3、4。长题基线 19/24、开启 24/24 达到 512 词元上限。代码整份均未核准，片段另计。清理后词元逐项相同 42/48，剩余 6 组差异未定因。独立安装、卸载、缺第二组日志拒绝均复核。实例正常退出，端口和卡 2、5 均已释放。

[独立验证包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-degrade-20261222/dev223-tested/DemonCAT-effects-degrade-dev223-blue-a88954e617d3.zip) SHA256 `a88954e617d34f800b9f23271bcc085d965fa5ccfa2c40b981d66a60946ef88e`。产品 `af91b1b2d`，验收 `d6522b0a6`，原件 `f438d5b3391e35df4a41928d2b6e0852cf6f64817715116ce18e979f599da998`。详见 [effects-rc2.json](effects-rc2.json)。

四项常规保留 dev221，NaN 仅用独立 dev222，三档输出退化只认 dev223。所有实测绑定各自制品，未发布。新增真实模型及黄区现场 ELF、多成员 TP 尚需对应资源和授权。本轮专用设备任务已收尾，未安排自动续窗。精准机理按原队列独立承接第 31-B 条，不挪用现象证据。

## 2026-12-22 18:01 +08 · dev222 / qfx222a

124 蓝区 Qwen4 专用实例独立 NaN 验证，dcat 和注册表共 48 份响应。50 次采样调用，96 个有效位置每行一个，采样内层与 vLLM 原生计数均逐行匹配 96 个 NaN。原始 NaN、正负无穷均为零。开启期间贪心 8/8 与基线一致，随机 8/8 为六个 ID 0。清理后整段重现 13/16，双组撤销且后查计数不增长，卡 2、5 已释放。MRv1 仅 CPU 和源码。

[独立验证包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-nan-20261222/dev222-tested/DemonCAT-effects-NaN-dev222-blue-8be9a9bbfe5c.zip) SHA256 `8be9a9bbfe5cbd11337f2852978af36e4eb70144228ec66f6427d7cd9003d70b`。产品 `7cae40b96`，验收 `032c01479`，原件 `1d1d6bd463d7720b2c582d33bcd15ebd361b9ebaeec3e6906e63309b295538be`。详见 [effects-rc2.json](effects-rc2.json)。

dev223 另用干净环境作低、中、高三档和长短题对照，保留原生停止策略。其他模型未获得设备授权。

## 2026-12-22 17:47 +08 · dev221 / qfx221a

124 蓝区 Qwen4 的四个常规现象完成 8/8 轮、288 份响应，双组独立撤销、后查计数稳定，卡 2、5 已健康释放。清理后整段重现 68/96。两组同一候选池 732 字，复用耗时 119/100 ms，开启时 153 种候选字，相邻重复 4/730。乱码有 7/16 份出现替换字符，一份输出可见保留标记。退化首答 46→11→46，48 份开启均截断，基线正确明确转错 14，另有 18 条未决。区分人工复核与首答计分。

[独立验证包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc2-20261222/dev221-tested/DemonCAT-effects-RC2-dev221-blue-bd459cd79df0.zip) SHA256 `bd459cd79df07e0d78038da5905a5bfd9549484d5c2593410335063aef974761`。产品 `f8d748c33`，验收 `e6f534c70`，原件 `5890edbb4eec882fbb4731fc5917a036b6b99830d69dfd136bbc79bbaae3335a`。详见 [effects-rc2.json](effects-rc2.json)。

单独验证 dev222 的 effect.nan，核对原生统计与实际采样分数。随后用 dev223 配对长短题和三档强度。保持所有旧包，另一模型未获设备授权。

## 2026-12-22 17:17 +08 · dev220 / qfx220a

蓝区 124 卡 2、5 双组各自确认 8 轮，288 份响应。清理时均无在途、包装撤销、后续计数不增长，整段重现 61/96。两卡释放。137 字版的生僻字相邻重复由 620/752 降至 5/752，输出首答 46/48 → 7/48 → 46/48，含 26 条未识别首答。乱码未证优于旧版。

[独立验证包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc2-20261222/dev220-tested/DemonCAT-effects-RC2-dev220-blue-600bd3aa1346.zip) SHA256 `600bd3aa1346c703814d59e7ed94e84669af35ccf1eae31e596b338e92fa97be`。产品 `ccf146ce8`，验收 `c6468d799`，原件 `c87ec9842f94921f071abe16c2780a18809a1a9c521b469f8a4d9802ac428fb7`。详见 [effects-rc2.json](effects-rc2.json)。

保持 dev219 和本次封包。dev221 仅以新制品复核分级候选、改进乱码和共同准备及撤销。其后单独验证 NaN。不改精准台账，31-B 另排。

## 2026-12-22 16:55 +08 · dev220 独立增量

原 dev219、dev204 及 31-B 排期不变。产品 `ccf146ce8`，两次离库构建同一 wheel `3039c6f904d965ebecad10434dbaf041dae7e5bf0d8f649c6f15b2ccf0bbf8d7`。两入口及隔离等 48 项通过，四栈采样 12 路 CPU 回放。验收 `c6468d799` 绑定问答集与原始回执。手动窗口 `qfx220a` 在 124 卡 2、5 通过占用、健康、权重和端口检查，PID 2242707，网络隔离。每项两入口分别核贪心与随机、两组消费和后续清理。下一步据实归档。NaN 保留独立验证，未混入本窗。

## 2026-12-22 16:28 +08 · 通用现象已合回

本地冻结 `065a093b4` 完成后，`codex/blue-v11-product-20261221` 已快进至 `e3e81adc6`，验收分支已合入 `cbcab6f8d`。产品增量为 4 个现象模块和版本号，合并后产品源码一致。相同 wheel 离库复验 45 项全过，含现象与精准两侧的入口隔离、具名查询、清理、旧代拒绝与双组日志核查。短期分支保留历史，不再单独维护。没有切换工作树、修改冻结 ZIP 或更新 LATEST。

当前无活动窗口，无自动重试。现象任务已交付用户本地候选，精准分母和历史实测不变。精准线仍保留 `qprod215t` 原件及两 TP 组、现场 ELF 和持久恢复限制，31-B 登记在下文，不因现象结果获得任何机理资格。

## 2026-12-22 16:26 +08 · 通用现象 dev219 蓝区签收

[本地冻结包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219-tested/DemonCAT-effects-RC1-dev219-blue-71b1b6ebc02c.zip) · [安装、命令和回退](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219-tested/README.md) · [双组实测](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219-tested/live.md) · [验收索引](effects-rc1.json) · [此前离线包记录](effects-offline-dev219.json)

- ZIP SHA256 `71b1b6ebc02ce9d2d9545e60ab486c620ec20f8c09282bfa5bde8f8ec278ddad`。产品 `e3e81adc6`，同一个 dev219 wheel `68d8e0c5de17a1b11fc5280e26bad6dc40ed0e3188d406c2557e3a03dccdafdf`。蓝区 A2 卡 2/5，Qwen4 W4A8 真实权重，DP2 × TP1、EP2、单 API，MRv2、eager，原生 Worker 扩展和本机原生 RPC。现场多成员 TP、ELF、其他模型、低中档实机单列待验。未动精准制品，未操作黄区或发布。
- `qfx219b` 复用同一健康实例。4 条独立预热最长 198.65 秒。正式 144 个响应，6 轮，dcat 和注册表各按复读、乱码、生僻字顺序实测。每轮同四题分别贪心、随机，开启前、开启中、清理后分列。双组实际复读 720/768 行、乱码与生僻字各 768/768 行改分。连续同词元最长 48，乱码有空格、混杂标点和语义偏移，单词元候选 33 个，生僻字开启的 16 份回复都出现候选字，同时有重复。
- 所有客户端控制成功回执仅首组可见，退出 3。独立按两组启动成员、boot、generation、receipt 核对每轮启用、两次活动查询、清理及两次后查。计数停止、pending 为 0、包装撤销，48 份新请求成功。与本轮基线逐词元一致的贪心 0/24、随机 22/24。贪心按题首差位置 0、9、1、12，清理后六轮同题相同，短预热仅能核首 6 个词元，不据此认定完整恢复或定因。
- 复测正常退出 0，未发现强退子进程，16:24:28 卡 2、5 OK 且无计算进程，fuser 空、容器移除、端口释放。原件 SHA256 `6bc11880b6b113ddc5880251fdaf8e0660288bab80eba8711ba4340f2855f61b`。ZIP 离库安装、两个名称入口、内附日志命令、缺员反例及卸载通过。

## 2026-12-22 16:02 +08 · 冷启动边界和复测 qfx219b

首窗 qfx219a 仅有两个同次 idle 查询回执，首批未启用的 HTTP 生成在 150 秒超时。两个 Worker 在第 154 秒才报告进入 GBSA，退窗时编译尚未结束。API 按 40 秒退出预算耗尽后由本实例原生进程管理器结束剩余子进程，主进程返回 0。记录为失败，未启用任何现象，不授予恢复资格。两卡健康、空闲、fuser 空、容器移除，原件 SHA256 `6b2aecc8f059bf4b97dccf617e88aa18e0254054326fe704d6352118553e422d`。新窗使用相同 dev219，输入中仅 `effects_trial.py` 变动，增加无注入双侧预热请求，最长 600 秒，独立于正式对照。单窗寿命、权限与卡位保护不变。

## 2026-12-22 15:53 +08 · 现象独立窗口 qfx219a

已取得独立开发实例授权。124 卡 2、5 早先检查通过，dev219 按输入摘要 `eabe44b770da5cf2b567cef6132d70c403dcbffb283ff3568f0097d8b9ee9200` 启动。工具 `8b8fe2b51`，无设备预检 FINISHED，容器网络 none，回环 19749，原生 `vllm serve`。两侧 Worker 已加载扩展，日志 DP0/EP0、DP1/EP1，各 TP1。监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qfx219a` 的 `guard.log` 和 `device/`，同名程序不得重复启动。预案为每个入口三轮、每轮两种采样、先核在线撤销回执再用新请求复查。此前待授权记录保留为历史。

**精准线后续第 31 行**　[旁路资料](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/row31b-review/README.md)（归档 SHA256 `8e6333866ee1f62f184fedf9a36ec8c72f5401836dce44cdf51fb15d28319330`）只作为 CPU 与历史健康对照。沿用三层绑定和同一恢复协议。31-B 先核 Qwen4 单读者 QSA 的正常 DQ，仅在实际 `npu_quant_matmul(pertoken_scale)` 的私有副本使用同请求前一位置原尺度。长预填先于连续解码，按请求生命周期、DP、分片、逻辑专家和代际区分，清理历史。禁止跨请求 roll，编码和权重保持，零点须真实存在且被读。分别记录无供体、同值、改值、实收、读者与输出。后续共享、W13 的 `grouped_matmul_swiglu_quant_v2(x_scale)`、W2 的 `npu_grouped_matmul(per_token_scale)` 和 V4.1 A8_INT_FUSED 的 `npu_dequant_swiglu_quant(activation_scale)` 各追真实读者。msProbe 分核健康、开启、清理及生产和实收 q/s。31-A 提前反量化另验，旧 F36 的 s/256 保留固定倍率原口径。未改现象制品，无新增实机资格或设备窗口。

## 2026-12-22 15:41 +08 · 通用现象 RC1 当前候选 dev219

[独立本地候选](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219/DemonCAT-effects-RC1-dev219-d37a2f7757f2.zip) · [配置与回退](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219/README.md) · [验收边界](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/dev219/verification.md) · [索引](effects-rc1.json)

产品 `e3e81adc6`，工具 `d5598da38`。本次只交付三项通用现象的待实测候选，范围和机理台账相互独立。dev218 预览及记录留档。新增每次 RPC 的独立 receipt 和 Worker 原生日志，避免同代清理重试时混入旧回执。按实际启动 TP/DP 成员及 boot，用 `tools/service_validation/effect_receipts.py` 的 `cycle` 依次核 inject、活动 query、clean、清理后 query 与相应日志。缺员、重复、错组、换代和隐藏组拒绝均不能签收。离线核实不改变客户端 first_group_only 的含义。日志不含原始别名、词元、输入和分数。

44 项安装包测试通过。归档四栈与固定前缀分数回放已在 dev219 安装包复核，计算和采样适配与 dev218 相同。候选 ZIP SHA256 `d37a2f7757f27d430bf7655c92df6cf12d47d55a4d309aa2295ae3c36e7dbba4`，wheel SHA256 `68d8e0c5de17a1b11fc5280e26bad6dc40ed0e3188d406c2557e3a03dccdafdf`。已从 ZIP 在临时空环境核安装、入口和卸载。前窗已释放，未启动新的开发实例。仍待用户自启的合规实例或单独的开发实例许可。真实生成、持续与中途清理、DP2 现场独立收据和新请求通过后再冻结并合入。当前产品分支仍在 dev216，短期分支仅四个现象模块与版本变动，祖先及构建输入一致性已核。

## 2026-12-22 15:38 +08 · 通用现象 RC1 · 离线候选

[验收索引](effects-rc1.json) · [候选包](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/DemonCAT-effects-RC1-dev218-720ce99689b5.zip) · [使用说明](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/README.md) · [证据及待验边界](D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/dcat-effects-rc1-20261222/verification.md)。

先行范围仅为 `effect.repeat`、`effect.garbled`、`effect.rare_char`。从 dev216 产品 `15b68f25d` 分出 `codex/blue-effects-rc1-20261222`，独立工作树。候选 dev218 产品 `0dee1f985`，分离验收 `87c82af6c`，wheel SHA256 `96e8efebd9345b57b0f6a071555bfaca837f5e746c03edb0531bf3d7477d9e28`，ZIP SHA256 `720ce99689b56aca53faec84d3326b29c6ede48f795b67da48f347b4e44943b3`。沿用同源完整 wheel，在独立环境安装，不覆盖精准版、旧包或同名命令。离库 43 项通过，原生接口归档四栈 12 组、CPU 每种 Runner 1,200 批，另核包外旧入口 2 项。已从 ZIP 装入空环境核两个入口和卸载。

首版普通 MRv2 曾误将含正常词元的 decode_query_len 认作草稿数，按实际配置和当步修正。历史 qse32 未注入分数的生僻字初档 0/31 最高分改变，独立调档后 17/31，qte41 另 6/8。固定前缀分数回放不等于新生成或原生分词器实测。原生 DPLB 只回首组的反例已复现。每个成员回执、真实调用、分数变化、文本表现和恢复分列。采样器未到达、无有效历史、受限候选等不可记命中。

15:28 +08 只读核对 124 卡 2/5 均 OK，无计算进程，fuser 均 1，/home 可用整 GiB 66。上一窗已释放，专用容器与守卫未在运行。旧精准启动器会取消开发模式，DedicatedWorker 继续拒绝该模式。用户自启且已获准的独占开发实例或对新开发实例的明确授权尚缺。未开窗、未动服务、未发布。下一项是在相同制品上测贪心、随机、混合、持续启停、文本现象、真实 TP 采样归属和 DP2 逐组清理。只确认首组时不能认定完成。通过后冻结现象版并把短期分支增量合回唯一产品主线，复核同名命令、安装和精准路由。已核当前合回路径仅涉及三份现象模块和版本文件。原 41 行台账、机理资格与待现场项不变。

## 2026-12-22 10:59 +08 · Qwen4 蓝区双卡接续结果

[结果及各轮输出](blue-20261222.md) · [机器索引](day-20261222.json) · [41 行](declared-blue-41.csv)。本次 6 窗 26 轮，蓝区合计 10 个成功窗口、56 轮。每项均分别核查 dcat 和注册表的消费、持续生效、清理恢复及审计。跨 9 个 wheel 实测 28 个公开操作、24 个主库行。其中外置清单双引擎 27 项和内置单组 TP2 局部 1 项。设备及端口已释放。

第 12、19、23、39 行的新交付链需要两个 TP2 组。第 38 行还缺双组数据 SUM。第 2、21 行联合只读，未授权写入或重启。现场单 API、四成员、实际分派和 ELF 待验。未改冻结包，未发布。

## 2026-12-22 10:58 +08 · qprod215t · 蓝区实机

[索引](qprod215t-index.json) · [逐轮复核](qprod215t-review.json) · [41 行](declared-blue-41.csv)。qprod215t 已清理、审计、释放并归档。第 38 行仅核第 3 层 o_proj 的一组 TP2。dcat 20 步、注册表 19 步，各 728 行。4992 个发送样本与本秩峰值 /127 参考一致，若共用两秩最大峰值会有 2258 处不符，39 步均有区分。2496 个 BF16 和样本及 combine_and_mix 的 prev_block_output 实收核对通过。清理和审计 2/2，首波两入口各 1 题均未见输出变化。未证明 Native 或 INT8 传输。

dev215，wheel ea70ceba2c99274f4ae774b8a42e621d7d63640c0bbb332c08fb9ca459e46ea7，清单 内置单组 tp-sum 专项（未选择外置文件），归档 826e04c6b9be434c6b99edad47da39799a798f51c8c8f15643b1ac7165211b00。单 API、DP1×TP2，卡 2、5。2026-12-22T10:58:17+08:00 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 可用整 GiB 65。不授予 .84 四卡或黄区 ELF 资格。下一步合并蓝区分版本验收索引，按实际拓扑和变体回填 41 行，保留现场待验。

## 2026-12-22 10:43 +08 · qprod215v · 蓝区实机

[索引](qprod215v-index.json) · [逐轮复核](qprod215v-review.json) · [41 行](declared-blue-41.csv)。qprod215v 已清理、审计、释放并归档。第 16、17、32 行及第 20 行图像前驱，双入口 8/8 轮持续消费，清理和审计通过。按三波各自核对两个引擎的实际读数，共 56 次图像读取、14336 个图块，未计旁路缓存。两轮图像前驱各 7 对。首波注入变化 14/16，清理同输出 16/16。其他波次不作逐题归因。

dev215，wheel ea70ceba2c99274f4ae774b8a42e621d7d63640c0bbb332c08fb9ca459e46ea7，清单 d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，归档 d470d2fb7582f71a1f18c28c46b1d3bc079d730103de9e1aeae60b3edb5e4785。单 API、DP2×TP1/EP2，卡 2、5。2026-12-22T10:43:20+08:00 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 可用整 GiB 65。不授予 .84 四卡或黄区 ELF 资格。下一步用相同 dev215 wheel 独立核第 38 行单引擎 TP2 入口。

## 2026-12-22 10:27 +08 · qprod213x · 蓝区实机

[索引](qprod213x-index.json) · [逐轮复核](qprod213x-review.json) · [41 行](declared-blue-41.csv)。qprod213x 已清理、审计、释放并归档。第 26、28 行双入口 4/4 均在两秩 10/10 位置实收，清理及审计通过。第 26 行是私有残差，第 28 行是分母代理。注入变化 14/24，清理同输出 21/24。保留[首个复核异常](qprod213x-first-review.json)。第 28 行注册表秩 0 空步为 3/4/4，调度零 token 且请求表为空，入口增量与 6 个请求相符，所有业务及恢复字段严格一致。旧复核器漏识别该适配器。完整新版工具要求新版视觉目录，故以原 d842cbfeaacd 工具配合 aa4f2cb2d 的 paired_text.py 单文件修订，逐文件核实，35 个回归通过。未改产品与实机原件。

dev213，wheel cc73cd277a73237aa880b1613a923a65bef823ec65377bdc2fce0dcb496efc31，清单 d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，归档 b8586581ab33e99dca1c575b356a87b6fa5568e8e67be64a1acacec1bee66e36。单 API、DP2×TP1/EP2，卡 2、5。2026-12-22T10:24:08+08:00 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 可用整 GiB 66。不授予 .84 四卡或黄区 ELF 资格。下一步按 5c 用 dev215 独立核对视觉四项。

## 2026-12-22 10:09 +08 · qprod210x · 蓝区实机

[索引](qprod210x-index.json) · [逐轮复核](qprod210x-review.json) · [41 行](declared-blue-41.csv)。qprod210x 已清理、审计、释放并归档。第 7 行 MLP、第 3 行 SwiGLU 均为两入口两秩各 40/40 位置有实际读取。第 24 行分类采样计数复用两入口各 4 个序列满足同请求同种子不同位置。六轮恢复与审计通过。注入输出变动 24/36，清理后与基线一致 33/36，差异原因未定。

dev210，wheel 19c12024b21262c4a9988027fd140545fd2839138a4fa94f100f9ed65ac9bc15，清单 d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，归档 2adc2a57d072eab0af824d08a367458d3ea789c46a26481addb4193b3b920ca7。单 API、DP2×TP1/EP2，卡 2、5。2026-12-22T10:09:08+08:00 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 可用整 GiB 66。不授予 .84 四卡或黄区 ELF 资格。下一步按 5b 接续第 26、28 行注意力改写与实际读者。

## 2026-12-22 09:53 +08 · qprod209x · 蓝区实机

[索引](qprod209x-index.json) · [逐轮复核](qprod209x-review.json) · [41 行](declared-blue-41.csv)。qprod209x 已清理、审计、释放并归档。第 41 行 kv.tail_corruption 两轮覆盖每秩各 10 个 QSA 位置。各轮每秩 210 次本次 V 新值尾部修改、读取与原址归还相等，合计 840 次。注入期与前基线相同 12/12，清理后 dcat 6/6、蓝区注册表 5/6。按消费及恢复登记，未证本批输出效果，不据单个回答判残留。索引版本字段取本次安装命令清单并核实 wheel 文件名。

dev209，wheel 85580f2e85bff0bd03dd50f8eba65152baef4451228bed93c06e811afbbba257，清单 d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，归档 86f92cc1ac67be9368e4e99981e4f936cbebb13bd7c262e26ada866bc72bba2b。单 API、DP2×TP1/EP2，卡 2、5。2026-12-22 09:53:00 +08 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 67 GiB。不授予 .84 四卡或黄区 ELF 资格。下一步核 dev210 的第 3、7（MLP）、24 行正式双入口，保留真实分类采样条件。

## 2026-12-22 09:48 +08 · qprod211x · 蓝区实机

[索引](qprod211x-index.json) · [逐轮复核](qprod211x-review.json) · [41 行](declared-blue-41.csv)。qprod211x 已清理、审计、释放并完成完整归档回放。第 7 行专家超额和第 13 行路由舍入各 dcat、蓝区注册表一轮。4/4 均 38 步，40 层均有变更并被读取。每轮 465920 个业务路由对。合计跨 DP 931304，其中空载持有者 93554。两秩读回、清理及全组审计通过。注入输出变化 54/56，清理同输出 42/56。第 13 行仅证分数到实际读者，不单凭分数判断逻辑换员或回答成因。qprod208x 原始失败仍保留。归档传输时第 41 行按主机清理审计及退窗原件手工接续，本地初查误取已切换的 current_window，改按原窗口释放时封存身份核对。第 12、19、23、39 和 38 行已复核[单组历史与当前依赖](dev215-tp-reuse-20261222.json)，其中 38 可用单 TP2 组核新增实参差异，另四项完整交付还需两个 TP2 组。

dev211，wheel f25535367ab461e8284bdb91ddf1de6411961c4a541fc6ac4d15636c7786b242，清单 d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，归档 ad69a48de54475216200cad7ecb23a57ccadb0a3fc2a87fb16422ea7bce847c4。单 API、DP2×TP1/EP2，卡 2、5。2026-12-22 09:33:44 +08 2/5 OK，无计算进程，fuser=1/1，守卫、容器与端口均已释放，/home 67 GiB。不授予 .84 四卡或黄区 ELF 资格。下一步监看已过预检的 qprod209x 第 41 行，在确认清理和归档后接 5a。

## 2026-12-22 09:06 +08 · 124 双卡恢复手动验证

12 月 22 日重新授权本轮蓝区 124 A2 卡 2、5 的 Qwen4 专用实例。上次时限和 qprod208x 停止记录只作历史。继续单窗 3600 秒守卫、独占与健康前检、分项许可及退窗审计。错误先留原件，定位影响、修复并验证。确认状态干净后按原顺序手工复测或接续，不盲重试。硬件风险、归属冲突、恢复或身份不明时隔离受影响范围，查清后在授权内恢复，独立工作继续。无权重启、复位、停止他人业务、扩大联合持久写入、进黄区或发布。全局自动续窗关闭。

先复核 qprod211x 第 7 行专家超额和第 13 行路由舍入，按各业务步核全层分派、真实消费、回传、撤销及双侧恢复。dev204 冻结不动。后续接第 41 行和 5a–5c，TP1 不计实际 TP 汇聚。

## 2026-12-21 23:55 +08 · Qwen4 夜间终止点与独立候选

蓝区 124 卡 2、5 的本夜串行例外已在 qprod208x 首错时关闭。没有活动窗口、重试或定时续窗。最后设备检查为北京时间 23:16:37，两卡 OK，无计算进程，fuser 1/1，无监听，/home 余 66 GiB。没有停其他业务、复位、重启、持久项联合写入、黄区操作或发布。

[41 行台账](declared-blue-41.csv) · [逐版制品及实收索引](night-20261221.json) · [增量合同](dev215-roster.json) · [空目录复核](dev215-offline-replay.json)。台账前段保留 dev204 口径，新增列按版本列出声明、蓝区实测和未验项。

### 已冻结的现场验证候选

- 原包 `D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/01a24e14-8d23-7570-8fea-765708735e5e/q4-declared-dev204-frozen/Qwen4-dev204-model1-21ef7120835a.zip`
- 整包 SHA256 `21ef7120835a2bf50a49b862ee4ff160630e2dd3ae2715288f463fcaff612602`。同目录 `qprod204x-index.json` 独立保留。重新核对包及全部文件，原字节未变。
- wheel `0.5.0.dev2026122125` 的 SHA256 为 `2ff38c0de4fbd275d959a106d70608ae4aff5b8f0e6b21ac1d5f8048a28602b2`。外置 `q4.model.json` 为 `d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980`。客户端 `paired-accept.pyz` 为 `1b428f811fce84c1537dddf3575b7d431ad42f0574cac0bcebc3aa7deeb17501`。

[dev204 八轮](qprod204x-index.json) 在同一 Qwen4 实权重服务执行。单 API，DP2×TP1/EP2，不设置旧任务名。按 dcat、蓝区注册表顺序，各轮均有实际消费、持续生效、clean 状态恢复和审计。清理同输出只记相应样本。

| 轮次 | 行 | 公开名 | dcat 清理同输出 | 注册表清理同输出 | 限定 |
|---|---|---|---|---|---|
| 1–2 | 9 | quant.saturation | 1/1 | 1/1 | 首波，40 个融合 W2 浮点源缺证 |
| 3–4 | 18 | norm.output_gain | 6/6 | 5/6 | 一份不同，原因未定 |
| 5–6 | 20 | projection.input_buffer_swap | 2/2 | 2/2 | 首波，文本前驱 |
| 7–8 | 11 | quant.activation_requant | 1/1 | 1/1 | 首波，40 个融合 W2 浮点源缺证 |

### 各版本增量和停点

[dev205](qprod205x-index.json) 第 10、31、37 行 8/8，批共享第三波首次核到同槽改码与改尺度，后续缺明细处未知。[dev206](qprod206x-index.json) 第 6、22、30 行 8/8，截断分别命中引擎 0 和 1。[dev207](qprod207x-index.json) 第 14、15、40 行 6/6，状态恢复通过，29/36 份清理同输出。三次离线复核首错与采纳条件保留在对应索引。四个独立版本共完成 30 轮，15 个名称、13 个不同库行。所有 `FUSED_SOURCE_UNEXPOSED` 均不计真实命中。

[dev208](qprod208x-index.json) 0/4。第 7 行专家超额 dcat 完成状态恢复，第三波起触及 `EP_LAYER_BUDGET`，36 个业务步只有 13 步完整明细，审查报 `IMAGE_EP_ROUTE_READS`。该项未通过，注册表及第 13 行两入口未执行。23:16:14 守卫退出。[dev211 分页](dev211-route-transport.json) 只重放前 13 步和合成载荷，不回填缺失明细。dev209 补第 41 行，dev210 补 3、7 的 MLP、24，dev212 补 12、19、23、39，dev213 补 26、28，dev214 补视觉，dev215 补 38，均未新增实机。

### 离库复核与下次条件

- dev215 离库复核包 `D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/01a24e14-8d23-7570-8fea-765708735e5e/q4-declared-dev215-offline/Qwen4-dev215-offline-35abfa3be714.zip`，整包 SHA256 `35abfa3be71492a49e2393222ae0621d3c58a61aa5b9a85336c0ef142dca13f5`。独立目录，不替换 dev204。版本 `0.5.0.dev2026122136`，wheel `ea70ceba2c99274f4ae774b8a42e621d7d63640c0bbb332c08fb9ca459e46ea7`，同一外置清单，客户端 `f24cb8ecd3ea2e28d0d0ef696b6bf6f01c82c8fb8921249c799438bd75d20c27`。
- 14 任务 44 组合扣除联合只读的 5 个持久组合，7 对普通与专家入口合并，剩 32 个名称、28 个主行。专项 65、跨模块 192、清单 25 项分组通过。全新临时目录隔离安装，两个进程重导出和核验 96 个动作，JSON 和 CFE 字节均一致，错误清单摘要被拒绝。负例初次重用正例输出路径触发文件已存在，未算作拒绝证据，分开路径复测。
- 第 2、21 行仅发现，完整写入需事前声明重启恢复并另获授权。1/4/5/36 为配置，8 未触发，25 范围外，27 引用 15，29 硬件不符，33–35 依次缺实际分区发射、融合加数边界、同输入归约次序。未扩大资格。
- 需新的设备许可和完整前检后，优先核第 7 行与 13 行分页后双入口实际分派与回传。后续第 41 行及 5a–5c 按真实拓扑推进。词表汇聚与 TP 数据 SUM 不能用 TP1 签认。黄区 .84 8181 独立专用实例的单 API、双引擎、两个 TP2、EP4、实际业务中间件、现场 ELF 及全组恢复仍待现场验证。

## 2026-12-21 23:52 · dev215 两个 TP 组的离库回归

[离库索引](dev215-offline.json) · [41 行](declared-blue-41.csv)。产品 42284455d、验收 78e9bc3a8、wheel ea70ceba。第 38 行单独核对两个有序 TP 数据 SUM、有效行与物理补齐、回拷和 HC 读者，排除控制 MAX、EP 及 RS。未证 Native 实调或真实 INT8 传输。安装版专项 65/65，跨模块 192/192，独立清单 25/25，测试组有重叠。跨模块初次 191/192，旧负例把已开放的共享尺度当成应拒绝项，a5e8783ba 改验同库存绑定成功及错名或路由回执拒绝，未改产品。e2264d562 对照历史 44 组合，移出 5 个联合持久组合，7 对普通与专家入口合并，离库 32 名称 96 动作，涉及 28 个主行。 接续归档与 41 行核对。设备链维持停止。

## 2026-12-21 23:43 · dev214 视觉投影离库回归

[离库索引](dev214-offline.json) · [41 行](declared-blue-41.csv)。产品 59c4fae3d、验收 17d762d0f、wheel 73881cd1。视觉单塔复用，绑定按实际成员和图像塔入口验证，31 名称、93 动作。离库 87/87。第一次包含历史参考测试时缺开发模块 dcatpfi_tools.b3_effect，单独以原源码运行该 1 项通过，不装回产品，不合并计数，首错及 SHA 见本版 source-visual-metric.json。启动回执、缓存栅栏和 CPU 消费均不代签设备。 接第 38 行，仅限普通 TP 数据 SUM。续窗保持关闭。

## 2026-12-21 23:37 · dev213 注意力读者与补齐

[离库索引](dev213-offline.json) · [41 行](declared-blue-41.csv)。产品 eb7d89f47、验收 d842cbfea、wheel cc73cd27。离库 81/81，27 名称、81 动作。四成员 CPU 先跑空步再走 3 个有效行、4 个物理行。第 28 行首 3 键不命中，下一步完整键组按实际投影取证。两种消费者各 10 层，逆序卸载及重开检查通过。仅本地封存窄范围输入，未开窗。 接第 5c 的视觉与 TP 数据归约。续窗保持关闭。

## 2026-12-21 23:33 · dev212 词表汇聚离库验证

[离库索引](dev212-offline.json) · [41 行](declared-blue-41.csv)。产品 0ee27b2f8、验收 e0f03819d、wheel 0a1447d1。外置声明未改，25 名称、75 动作，离库 111/111。第 12、19、23、39 行仅绑定具备词表汇聚的每个实际 TP2 组。四成员 CPU 回放覆盖持有者与非持有者、错组、汇聚缺失、换代、切换与回滚。第 12 行只验证小块还原，未作设备写入。DP2×TP1 排除这四项。设备链维持停止。 接续第 26、28 行的注意力实际读者和物理补齐检查，不为历史输出差异重测。

## 2026-12-21 23:27 · dev211 离库分页修复

[构建](dev211-offline.json) · [原件传输复核](dev211-route-transport.json)。dev211 55fa6f845 / 9c6740659，独立 wheel f2553536。离库 104/104，21 个名称、63 个动作。保留每页 3 MiB、每秩编码 24 MiB、每秩解码 48 MiB 和单层 2 MiB 上限，分派回执与列分片回执禁止混用。原件前 13 步缩小测试页后 status 6 页、clean 12 页，复原字节一致。合成 39 步仅限载荷容量，各秩 3 页。全步判据保留。新输入 d401b5e6 仅在本地，从指定提交导出。没有新设备窗，也未补签 qprod208x。下一项为四成员词表的接线和离库核验。

## 2026-12-21 23:20 · qprod208x 首错后停止续窗

[失败索引](qprod208x-index.json) · [局部回放](qprod208x-review.json) · [41 行](declared-blue-41.csv)。dev208 产品 77b71c568、工具 b7409708a、安装包 cd224052、客户端 035235b6、外置清单 d4ae4a8f。23:03:18 至 23:16:14，卡 2/5 守卫结束，无停用他人容器。23:16:37 两卡 OK、无进程和设备句柄、端口无监听，/home 余 66 GiB。归档 `.codex-tmp/dcat-blue-1215-service-qprod208x/evidence.tar.gz`，SHA256 `a2e3515cf975a44be0abe211085e925b6af8d778c2a9075a2c22fb5f20b99acb`。

第 7 行专家超额 dcat 已执行四波，归还原值、清缓存、两侧读回及审计通过。最后业务查询为 36 步，准备与停止为 48、49 步，明细从第三波起触及 EP_LAYER_BUDGET，只保留前 13 步。原工具要求全步留存，报 IMAGE_EP_ROUTE_READS，完成数 0/4。前两波按完整 40 层和两成员复算 99,840 条路由，49,458 条跨 DP，15,969 条在本地空载侧计算。后两波只能核累计量，未补造明细。注册表专家超额和两入口路由舍入未执行。

本夜例外因首错关闭，不续窗。dev209 第 41 行、dev210 第 7 行 MLP 与第 3、24 行已封本地输入，68、59 项离库通过，未占卡。先补有界多页与审计反例，再按原顺序推进后续离线适配。

## 2026-12-21 23:00 +08 · qprod207x 退窗与缓存复核

蓝区 124 卡 2、5 真实 Qwen4，单 API、DP2×TP1/EP2。22:43:27 至 22:57:33，守卫 67838。六轮在同一实例中按 14、15、40 各走 dcat 与注册表。第 15 行先在无许可阶段正常解码再复核绑定。每个入口的两名成员均有实际读者记录。每成员第 14 行 10 层共 180 次，第 15 行 30 层共 540 次，第 40 行 10 层共 60 次。第 40 行是整对 KV 错址，独立 K 补偿不互认。清理后六题逐 token 相同数依次为 4、6、4、5、6、4。状态恢复、全组审计均通过，输出差异未定因。22:57:44 两卡 OK、无计算进程、端口空闲、两项 fuser 均 1，/home 余 66 GiB，守卫未干预其他任务。

原件 SHA256 `91e35b2b7801e11d682237001a30db702d1dbce21361319f85a78e4769e14b33`。首错 `TEXT_RESTORE`、制品、客户端、清单、复核工具与分秩读证见 `qprod207x-index.json`、`qprod207x-review.json`。原件与运行制品不变。dev208 的 7 专家超额和 13 路由已通过安装、回退和 87 项离库回归，四成员模拟 17 名 51 动作。仅在独立预检与资源条件通过后安排本次两项。无 2/21 写入、现场、重启或发布。

## 2026-12-21 22:41 · qprod206x 正常退窗并核清边界

[增量索引](qprod206x-index.json) · [原件复核](qprod206x-review.json) · [41 行记录](declared-blue-41.csv)。dev206 产品 ed8c04d9d，0.5.0.dev2026122127，wheel 2477adb4ca32a86cc05c57e83262f4c1f743f4f92c53de4ceea96e9922294f16，客户端 f6c6f7b8，外置清单 d4ae4a8f，同代双引擎 Q4 DP2×TP1/EP2。124 卡 2/5 守卫 22:24:34 至 22:38:34，停止其他任务 0。22:38:46 卡均 OK，无计算、句柄、端口及测试容器残留。原件 `.codex-tmp/dcat-blue-1215-service-qprod206x/evidence.tar.gz` SHA256 827a88bbeb44cd425656d6c02bdb689414a99f6a17e8ab959fffacb1d9dc9b35。

三行四变体 8/8 双入口按实际适用范围持续消费、全员恢复及审计。首次离线 DECLARED_TEXT_DELIVERY 保留。第 6 行 dcat 的长题只调度至引擎 0，注册表只在 1。三波每波各 40 个跨界位置，十层各 40 次，另一组短题与空步无误写。两入口分别 `changed_all_workers=false`，不能声称每入口双侧均有越界。清理后同输出 5/5、5/5。第 22 行 5/6、6/6。第 30 行偏高 6/6、5/6，偏低 6/6、6/6。输出差异不归因。下一步 dev207 仅第 14、15、40 行单独预检与许可，四卡及真实 ELF 待验，2/21 联合只读。

## 2026-12-21 22:22 · qprod205x 退窗及共享尺度复核

[增量索引](qprod205x-index.json) · [八轮回放](qprod205x-review.json) · [41 行当前范围](declared-blue-41.csv)。dev204 冻结包与回执未变。dev205 为独立增量，产品 081a185cd、版本 0.5.0.dev2026122126、wheel 0cd77dc4adc13b0bd7ab2201009d32f1fc566e602f84acbc75a62add5baee945。客户端 f6c6f7b8、同一外置清单 d4ae4a8f，完整摘要和安装身份见索引。真实 Q4 单 API、DP2×TP1/EP2、无历史任务名。第 10 行批共享与单行放大分别验，第 31、37 行各一项。dcat 和蓝区注册表共 8/8 轮持续实收、清理与全组审计通过。21:46:32 至 22:11:43 守卫自动退窗，未停止其他容器。22:11:54 卡 2/5 健康空闲、无句柄和端口残留。原件 .codex-tmp/dcat-blue-1215-service-qprod205x/evidence.tar.gz，SHA256 14267de1fb4021b6ef2ee387edc3ac45d3b98548ec0e48acbbd6343be016cabe。

第 10 行共享前两波无同槽双改。第 3 波（下标 2）在双方各保留 23 步时核到普通投影 12344 / 12342、专家 197528 / 197480 个同槽双改。8 题中注入改变 4 / 5，清理同输出 7 / 4。后两波专家明细分别止于 23 / 39 步，双方累计均达 55 步，后 32 步各入口有 1920 次读者增量。专家逐槽计数缺失处为未知。尺度放大 dcat 首波恢复输出 0/1，注册表 1/1。31、37 两入口首波均 1/1。输出差异不定因，第 10、37 行各按计划明确列出 40 层未暴露的融合 W2 浮点源。下一项 dev206 增量只验 6、22、30 双向，dev207 并行准备 14、15、40。2/21 联合只读，现场四卡、真实 ELF 及重启恢复待验。

## 2026-12-21 晚 · dev204 蓝区冻结

[候选构建和无设备记录](declared-kit-dev204.json) · [独立实测索引](qprod204x-index.json) · [八轮原件复核](qprod204x-review.json) · [41 行接续](declared-blue-41.csv)

北京时间 21:14:05–21:34:20，124 A2 卡 2、5，qprod204x 真实 Q4 单 API、DP2×TP1/EP2。未设历史任务名，同一服务同代双 Worker，依次 9→18→20→11，每项先 dcat 后蓝区注册表，8/8 轮启用、连续查询、消费、清理、缓存与全员审计通过。第 9、11 行每入口 1144 个有效位置，第 20 行各 504 个。9/11 各 40 个融合 W2 的浮点源标 FUSED_SOURCE_UNEXPOSED，不能计作生产覆盖。18 两入口各有十层双侧读证，注入改变各 4/6，清理后 dcat 6/6、注册表 5/6 同输出，后者第 5 题第 3 个 token 首异，保留未定因。其余仅比较首波，各入口 1/1、2/2、1/1 恢复同输出。守卫正常结束，0 次停止其他容器，21:36:12 两卡 OK、无进程，设备句柄与端口已释放。原件见 `.codex-tmp/dcat-blue-1215-service-qprod204x/evidence.tar.gz`，SHA256 `0784e294d021a7c283f6e96daa9f09885a07b55506b81a0cffd311d5d4d63dc2`。

冻结原包 `D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/outputs/01a24e14-8d23-7570-8fea-765708735e5e/q4-declared-dev204-frozen/Qwen4-dev204-model1-21ef7120835a.zip`，SHA256 `21ef7120835a2bf50a49b862ee4ff160630e2dd3ae2715288f463fcaff612602`。wheel `2ff38c0de4fbd275d959a106d70608ae4aff5b8f0e6b21ac1d5f8048a28602b2`，外置 q4.model.json `d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980`，配套黄区客户端 `1b428f811fce84c1537dddf3575b7d431ad42f0574cac0bcebc3aa7deeb17501`。仅本地候选，包内冻结时的无设备记录不改，新增蓝区实测在包外。现场 .84 双 TP2 组、EP4、真实业务中间件及 ELF 待验，不发布。两项联合持久只读，11 项逐条保留原因，24 项历史任务先从 10/31/37 的四个操作在独立候选接入。夜间临时许可仅限 12 月 22 日 08:30 前、前窗健康验收后重新预检和单独许可，禁止异常自动续跑。

优先读 queue-state.json 的 `device_hold`。记录为 `HOLD_124_MAINTENANCE` 时禁止对 124 开设备窗或自动续跑。2026-12-16 17:07 负责人解除维护暂停。 [health65b](health-check65.json) 双卡无注入数值、通信、短长基线和释放通过。vrl21 的首错保留。用 dev1613 第 2 层独立复核 vr24、vre24、vrl24，旧第 3 层单列。后续为 vi22 的长题专项、Qwen4 和 V4.1 尾列第 41 行、第五批。以实时队列和原件为准。告警复发立即暂停新窗并报告，不自行复位。

按 [PLAN v1.8](../../../../PLAN-v1.md) 执行。当前状态从 [queue-state.json](queue-state.json) 中的 `handoff`、`current_window`、`last_window` 和 `preserved` 读取。[决定及首错](decisions.md)和各窗 review、scope、join、logits 按制品分别关联。记录的 HEAD 是检查时的父提交，最新提交另用 Git 核实。

工作树在 `D:/DemonCATPFI/worktrees/fault28-native-fa-publish/demoncatpfi/.publish/blue-v11-multiimage-20261207`。分支 `codex/blue-v11-contracts-20261207`。在此目录执行 `git --work-tree=. -c core.bare=false status --short` 和 `git --work-tree=. -c core.bare=false log -1 --oneline`。保留本地未跟踪的 `fault_injection/b3/service_qsa.py`，不混入制品。现场、资格、标签和 LATEST 无新增操作授权。

## 先认领已有窗口

在该工作树的 PowerShell 中运行以下只读检查。若卡位、标签、控制器或时间与记录不同，先核实际容器、begin、guard 和设备，不能盲开新窗。

```powershell
$u='docs/v1.1-20261206/entry-audit-20261207/v4-blue-20261214/service20'
$s=Get-Content -LiteralPath "$u/queue-state.json" -Raw | ConvertFrom-Json
$s.handoff | Select-Object at,head_at_check,status,action,guard_start,guard_deadline
ssh.exe -o BatchMode=yes npu-dual 'date -u; df -BG /home; docker ps --filter name=dcat-blue-1215-service --format "{{.Names}} {{.Status}} {{.Label \"dcat.task\"}}"; npu-smi info'
if ($s.current_window) {
    $id=$s.current_window.name
    if ($id -cnotmatch '^[a-z0-9-]+$') {throw 'Invalid ID'}
    $job="/home/dcat-q38-full-20261201/dcat-blue-1215-service-$id"
    ssh.exe -o BatchMode=yes npu-dual "cd '$job' && tail -n 2 bounded.jsonl && tail -c 650 device/trial.log"
}
```

124 只用卡 2、5。每次先验空闲、设备映射、容器归属、任务端口及 /home 剩余至少 10 GiB。Qwen4 使用 19729，V4.1 使用 19731。等待 TIME_WAIT 释放并重新试绑。一次只运行一个专用容器，控制器为对应远端目录下的 `guard_service20.py`，本地副本与 `check_atk18.py` 在 `.codex-tmp/`。仅处理已获授权且双重核验的实际 ATK 专用实例，不处理其他进程。不设置自动接续。

## 安全结束和断点

- 已启动的注入正常结束。控制器等待执行器 clean、全组空闲审计和恢复后，由容器内 service_window_controller 关闭自己的子进程并写 release.json。guard 自开始 3600 秒结束，容器内服务上限 3150 秒。禁止绕开已有短限。守护退出核实 bounded.jsonl 末行 guard_ended、device/release.json、device/state.json、device/after.txt、即时卡位和本任务容器已移除。release.removed 指控制 socket 已移除。
- 测试工具失败后只在身份、owner、两个 rank 和 marker 均安全时接续。以 service_window_controller.safe_resume 为准。若有 first-failure.json 且执行器正等待决定，先核实未改动或已 clean、恢复并审计。原实例内停止应给 in/resume-N.json 写入匹配的 session、上一执行器 SHA256 及 action=stop，仅作用于该次已核实的等待状态。状态不明隔离，保留原件，不重发 inject，不解除他人暂停或绑定。不要停止其他容器。
- 每个目录的 `in/inputs.json` 固定工具和 wheel。check/state.json 须为 FINISHED 且 inputs 一致。device 已存在的目录绝不再用于启动。每个 checkpoint 单独复核，工具与报表问题先回放。原件归档在本地 `.codex-tmp/dcat-blue-1215-service-<窗口>/evidence.tar.gz`，配套 evidence.json。远端同名目录保留 check、device、in、bounded.jsonl 等。复核 tar 的 check/files.json、device/files.json 每项 SHA 和 inputs，再执行 `python -B tools/weekend_lab/service_review20.py <窗口>`。状态文件中的检查时刻与上次提交不一致时以原件为准。
- 预检完成不等于实测。开关窗口、失败、阶段完成、汇报前同步 queue-state.json。先做 Qwen4 正式、独立测量、无插件同条件对照和带载，接着 V4.1 常规、长窗、测量和带载。之后按 §2 做 3、4、5a–5c。蓝区双模型全部可做项闭环后，再统一申请候选。禁止单独发首批。

## 已核记录和源码线索

首批 dev1507 的 Qwen4 和 V4.1 各部署见 [batch1.md](batch1.md)。第二批 dev1508 的 [qt8 正式回执](qt8-review.json)、[qte8 独立回执](qte8-review.json)、[两窗关联](qt8-join.json)、[实测数值](qt8-logits.json)和[机理记录](role-decisions24.tsv)保留。合并失败曾报 ENVIRONMENT_DRIFT，只差隔离测量模块，按 wheel 摘要独立核验后通过。保留 qt8 的五次输出差异。[qtplain8 对照](qt8-outputs.json)已完成，第 22 行 CFE 一次短题差异成因未定，见[首错和判读](decisions.md)。混批最后一题的缓存计数不能证明第一题命中。

第 3 批前读外层仓库 docs/side-review-20261215/cache-followup/README.md 和 trace/README.md。第 15 行分别验证 GDN 的 fla_npu 与 Triton、槽归属、同代际丢写与读回，V4.1 按原视图、scatter 和 MLA。14、40 分开核独立与融合、跨步消费和错写，核实对照及故障前的源差异。41 维持 DEFER。后续 7/13 核路由与合并、26/28 核目的区和双分块、8/33/35 核 CP 和模板、3/12 核激活及词表、19/23/24/34/39 核实际计算阶段、16/17/32 核卷积或线性路径、38 核实际发送区与组。沿用当前原语和安装制品，旁路材料只作线索。

## 第三批 GDN 续接注意

dev1510 的 qg10a 只读发现双拒，见 [首次选点](qg10a-review.json)。dev1511 产品源码 0e206a450 核实上游构造和 Ascend 两个补丁方法。离库安装、CPU 两种组规模和四镜像无设备预检见 build-dev11、install-dev11、cpu-dev11、cpu-dev11-groups 和 tp8-*-dev11。试验验证工具须另外核对七份源码和真实方法。以当前 [状态](queue-state.json) 中的 inputs 和 tools 为准，完整保留每次试验的输入。第一轮 qg11 的工具仍预期四份来源，qge11/qgl11 属于同一旧工具的本地未执行输入，禁止直接启动。后续定点验证必须重做输入预检。核实读回须同一请求代际、槽位、相邻位置且私有副本实际变化。独立测量和带载在正式入口后按顺序执行。Qwen4 第 14、40 行缓存预检和 V4.1 第 15 行本地源码单测不属于当前 dev1511 制品。

## 12 月 16 日早间更新

第 15 行 Qwen4 dev1511 使用正式 qg11b、隔离测量 qge11b、带载 qgl11b。已全部退出、核对卡位及审计，七项见 [qg11b](qg11b-gates.json)。继续第 14、40 行，随后 V4.1 同批。旧版的 K/V 成对交换不计作 K 错写及下一步读回。第 41 行维持 DEFER。不要启动 qge11、qgl11、qge10 或 qgl10。在途进度仍以 queue-state.json 为准。

后续按原队列吸收 12 月 16 日参考。7、13 先核当步 dispatcher，AllGather 的 expert_map、unpermute、abs 及非本地原零要分开记录。区分选择器逻辑 ID、log2phy 和共享专家拼接。5a 的 V4.1 词表计算核 compute_logits、裁剪和丢弃行，未采完整数值时保留未知。5b 的 Qwen4 GBSA 显式 out 与 copy 分列。V4.1 sparse_flash_mla_torch_adpt.h 里的 empty_like 不证明外部输出重定向。第 28 行保持分子与 sink，同一基准按两个块的质量查分母。33、35 取实际模板和工作核，非 A5 的零暂存空间不算证据。第 8 行核 PCP 真实恢复索引。5c 的 HCCL 用实际组的 SUM，库名和空 build-id 无法判路径。Qwen4 的 forward_oot 卷积、V4.1 展平 Linear 与原文 17 转置卷积分别核实。

## 12 月 16 日　联合缓存与后续旁路

qk12 的正式双入口、qke12 的独立测量首错和已核恢复见 decisions.md 及 qke12-failed-review.json。qkl12 只预检，不开。dev1602、dev1603 只在本地检验。dev1604 实装来源 e55bd5d3e，合并 Qwen4 第 14、40 行及 V4.1 第 15、14、40 行的测量。qke15 先诊断，正式与带载在 qk15、qkl15，随后 V4.1 的 vk15、vke15、vkl15。以 queue-state.json 已验证的实际最新窗口为准。不开无人值守设备接续。

外层 .codex-tmp/side-review-v18-20261216 与 side-primitives-7-13-41-20261216 补充以下核对。第 7 行分开 12 月 1 日有效 token 的 MLP 输出归零、专家超容量贡献丢失及历史整块清零。Qwen4 先核 amd/model.py 与 Qwen3NextSparseMoeBlock.forward，读者为 combine_and_mix，V4.1 另查 npu_hc_post。13 的 fused_moe.py 存在 _compute_router_logits 路径。查唯一生产者、逻辑与物理 ID、真实分发、合并，排除只换序和副本替换。41 的旧契约 K、ca63 真实 decode V 末 32 列、Qwen4 prefill V 单列、V4.1 私有联合 64 行末维及 20 输入替换分列，保持 DEFER。18 与 30 区分 ON 间对照与相对 OFF，带载实测代表限 30 高估和 22。38 的 INT8 源码 experiments/blue_rows14_40_38_20261201/hccl_quant.cpp 与 b3 三值分开，按组查实际 BF16 SUM 和全零 rank。28 的 CSA 原窗、压缩各分块，HCA 可混块，须核实际模板、有效输入及 sink。

第 5a 批补查外层 `.codex-tmp/side-primitives-19-23-39-20261216`。第 39 行 Qwen4 的截 K 保留代理，V4.1 尚无实测。按实际 Mm、Matmul 或 QMM 选点，复核 FP32 参考幅度公式、分片与 512 MiB backing 限制。第 19 行固定部分积精度分别核顺序、逆序与树归约。第 23 行输出代理与 FP16 乘加内部溢出分列。词表权重的所有者与真实 compute_logits 消费算子分别记录。

另按外层 `.codex-tmp/side-remaining-20261216/review.md` 逐批核验。Qwen4 A3 第 20 行分离投影共享准备量化输入时先查 apply_flattened 读 ndim 的可达性和实际分派，不据静态片段判现场失败。V4.1 第 26 行按 HC 地址核对连续覆盖 16 个位置四路。28 查多键、sink 和分子不变。38 区分 Qwen4 历史 HCCL 量化通知与 V4.1 三值 c10d。32 的第一个基线与后四个基线分列，视觉第 20 行单独取证。

### 12 月 16 日第 4 批与 V4.1 复核

Qwen4 先验公开 mlp.contribution_loss 3.0.0，按真实绝对位置偶数行在 HC 读者处替换私有操作数。历史整块清零只作对照，单专家超额合并权重丢失、13 的逻辑换专家分别核对。dev1605 仅预检，因 report 少 role/reader 改为 dev1606（eff013c97，fcf9a3c846d66b8d7626c6337fe44a0b201819c25351a44a6e0e6a95fecc7f05）。qm17 手动窗，qme17、qml17 只完成无卡预检，自动接续关闭。状态以 queue-state.json 的 current_window 和最新 handoff 为准。

按外层 .codex-tmp/side-v41-transfer-20261216/README.md 和 yellow-preflight.md 执行。第 1 批补证在下一次相容的 V4.1 2048 实例使用原短题和单序列 1536 个有效输入，必要时补 1024、1025、1026 临界对照。9 个变体分别核 QMM→QLI→有效 ID 集合与重排→MLA 压缩缓存与输出。10 共享尺度需实际同批，20 核有效末行。第 2 批补对齐 OFF、wq_a、QR、Q、KV、MLA 和残差。第 2、3 批的 3 种归一化和 5 种 SWA 实测范围仅第 0 层。小样层 0/1/2/3 对应原层 0/2/20/21，索引源、KV 源和共享消费者按角色记录，核长批转短批覆盖，reset 不代证清空。分列前三批 4 个制品。
镜像预检使用 40 层实际配置及量化描述另存证，与旧四层检查分列，实测分片、真实权重、A3 及 ELF 待现场。独立记录配置 SHA、index_topk、candidate_source_layer_id、candidate_topk_blocks、candidate_block_size、engram_layer_ids、sliding_window 和生效角色。V4.1 A3 在 124 缺失，窗口间按 §6.3 核空间与原 digest 后恢复。

qm17 已收尾，见 [首错](qm17-first-failure.json) 与 [决策记录](decisions.md)。dev1607 取提交 5be167bd230181a6aa0434dce195291146db48c3，wheel 及 SHA 见 [build-dev18](build-dev18.json)。qm18 已预检，其他实例以 queue-state.json 为准。A3 的原下载在 124 的 /home/dcat-q38-full-20261201/weekend-20261211/restore-v41-20261216-041628，SSH 重连后确认原进程仍在运行。先核该目录 state.json、pull.log、真实 PID 和镜像配置 ID。只在解压与导入结束、复核服务归属和机器状态后手动开窗，自动设备接续保持关闭。

第 4 批独立的路由与超额合并验证采用 dev1610，wheel 见 build-dev21.json。qr21b、qre21、qrl21、vr21、vre21、vrl21 完成无设备预检，均未开设备窗。先按 queue-state.json 涉及 dev1607 的六个手动窗口逐个核验，再按同样的双入口、测量、带载顺序核对 dev1610 的 Qwen4 及 V4.1。只读检查时核对各自 in/inputs.json 中执行器与试验哈希，不覆盖已经上传的目录。V4.1 A3 镜像恢复与清单验证保留独立回执。

V4.1 第 1 批定点补证已准备 vi22，只完成无设备预检。dev1611 源码提交 3f60153ec，制品见 build-dev22.json 和 install-dev22.json，目录 /home/dcat-q38-full-20261201/dcat-blue-1215-service-vi22。只在独立 2048、容量 8、TP2/EP2、前缀关闭的四层测量实例启用。已有第 4 批顺序与在用制品不变。对应的投影验证须另行手动检查和开窗。用 service_review20.py 复核原件，index_observation 分列实际可比项。常规 4 token 验证保留，附加 64、1024、1025、1026、1536、64 输入的 OFF、ON、清理后对照。1536 输入另保留 4 token，其余临界对照各 1 个 token。第 10 行共享变体同时提交另一道 63 token 短题，按实际同批判定。完整前缀、有效区间、Worker 和前向无法对齐时报告缺证。不得算作普通产品入口、完整权重或 A3 实测。

14:17 后以 queue-state.json 为准，原镜像控制器已退出。恢复证据见 v41-a3-pull54.json。PC 断点在 .codex-tmp/v41-rc1-a3-parts/ranges.json。运行时 active.pid 对应 v41_parts54.py，先核进程、分片和空间，不重复启动。只在原执行器退出后使用同一工具续传。verified 且逐层核实后，另查 124 空间与窗口再安排导入。qm18 单窗起点 14:17:36，人工跟踪截止 15:17:36，服务自身更短时限优先。活动和收尾以本目录 queue-state.json 及远端原件为准。

12 月 16 日 15:07 接续先核 queue-state.json、124 的 bounded.jsonl 和容器标签。原 qm18、qme18、qml18 已各自收尾。V4.1 vm18 实测两入口通过，后继 vme18、vml18 按实际状态判定。第 4 批后恢复 D032 的 41.tail_column，见 PLAN 第 2.3 节。
V4.1 A3 只在 PC 续传，监护 34040 在 .codex-tmp/v41-rc1-a3-parts/monitor.json 中记录阶段。核 monitor.pid、active.pid、ranges.json 和 transfers.jsonl，若进程活跃不另起下载。旧进程 14556 退出并释放锁后按 7200 秒预算和原摘要续传。暂停时在该目录创建 pause 文件，保留所有分片。人工暂停、磁盘和校验异常均须人工复核。监护不解压、不导入、不操作设备。只有核对完整 18 层后才按第 6.3 节安排窗口间导入。

12 月 16 日 15:31 生效。上段 PC 分片流程已由负责人叫停。74 片与人工 pause 均保留，下载器和监护退出，不再启用。仅用 124 直取 SWR，按 PLAN §6.3 核实完整 digest、下载与容器状态。窗口间执行 v41_image_restore45.py，核对 124 的 restore-v41-*/source.json、state.json、installed.json 和 pull.log。若已在拉取，先核 PID 和原件，切勿重复开进程。

12 月 16 日 15:45 复核。124 上 SWR 已完成，取件目录 /home/dcat-q38-full-20261201/weekend-20261211/restore-v41-20261216-073426。见 [两次取件及校验](v41-a3-swr60.json)、[dev1607](tp8-v3-dev18.json)、[dev1610](tp8-v3-dev21.json)。两版在无设备容器内核到完整配置，未加载模型。无需再次取件、导入或恢复 PC 监护。第四批按 queue-state.json 逐窗核查，先看 qr21b、qre21 系列与 qrl21，再看 vr21、vre21、vrl21。发现同一窗口开始记录时先核原件与现状，不重复开窗。

12 月 16 日 18:02 续接。第 4 批 vr24、vre24、vrl24 与 vi22、qt41 已收，原件不重跑。依 queue-state.json 的 current_window 先看有界控制器，qte41 为 qt41 同制品测量，接 qtl41 带载，再按 vt41、vte41、vtl41 手动逐窗。vi22p 在单独的 V4.1 multi-measure 验证共享尺度，已核无设备预检，未启动。沿用 dev1611，独立目录，输入摘要 d95bac9c7ffa2e612401354c27cc8e6d85b8194baff78a399c05ee31a712eb25。按 [决策](decisions.md) 核实触发，不继承其他模型或版本证据。新发现的资源冲突和设备告警按 PLAN 处理。

12 月 16 日 19:43。Qwen4 的 qs25、qse25、qsl25 均已归档并核验撤销，见[机理与状态复核](gate-identity74.md)。V4.1 的 vs25 复用 dev1614。先看 queue-state.json、124 同名 bounded.jsonl 和容器归属，已有运行只监看。按有效分片核准后接 vse25 独立测量再接 vsl25 带载，分别手动开窗。第 12 行词表并行开发在本地，未入 dev1614。5a–5c 后按 PLAN §4.4 做架构验收。

12 月 16 日 19:59。两个模型第 3 行均完成开发制品七项复核，见 [qs25](qs25-gates.json)、[vs25](vs25-gates.json) 和[计算关系、限制与首差](gate-identity74.md)。vsl25 已归档撤销并确认空闲，V4.1 小样在实测中走 TP 切分，缓存设置保持关闭。第 12 行词表映射坍塌用独立新制品，先补逐 rank 持有关系、单次写入及回滚、连续投影和汇聚的工具检查。仅新制品已有实测的部分更新范围。

12 月 16 日 20:29。第 12 行词表碰撞使用 dev1615，制品源码为 `3d3aaa96b`，核对[安装与用户入口](native-dev26.md)。四镜像完成无设备预检。首次 `qh26` 在只读准入时因验证器误识别分片而拒绝，未授权或注入，已核实撤销。[首错与重放](qh26-first75.json)保留。复测仅变更蓝区验证器。同名尾缀 b 的输入以 `queue-state.json` 为准，先看 current_window 与远端 bounded.jsonl，已经在跑的只监看。手动接续顺序为 Qwen4 正式 qh26b、独立测量 qhe26b、带载 qhl26b，再按相同顺序验证 V4.1 小样。任何未通过项先检查归档和恢复。第 19 行离线计算对照独立于 dev1615，未计设备结果。后续按 PLAN §2.3、§4.4。

12 月 17 日 15:13。 `658c1e9a` 已包含 dev35、dev36 两次制品提交。蓝区仍为手动单窗。先读 [当前队列](queue-state.json) 的 current_window、device_hold 和 last_window，再核 124 的 bounded.jsonl、device/state.json、release、控制器、实例与两卡。若本地尚无归档且 guard_ended 已记录，先归档和逐文件核 SHA，收尾后才能手动接下一项。下载只读，保留 124 原件。

- 第 39 行 Qwen4 [正式双入口](qx35-review.json)、[独立测量](qxe35-review.json)及[带载](qxl35-review.json)均已归档。dcat OFF 第二题一次首 token 220 → 561，见[分题差异](qx35-off-contrast.json)。[独立测量的候选行](qxe35-off-candidates.json)缺显式掩码，不能回填正式值。qxplain35 同请求顺序无插件对照，保留 in/range-requests.json 并与 in/inputs.json 交叉校验，按 §5.2 单独判状态。
- V4.1 依次 vx36、vxe36、vxl36，dev36 四镜像无设备检查完成，加载后按各自身份验 wo_b、TP 归约、回拷与首个 HC 实收。旧 qctrl34、vctrl34 仅为私有对照。脚本状态以队列与各窗真实回执为准。
- 第 5b 批先核[第 8 行](pcp-review.md)，再接 26、28、33、35。26 的离线反例与新原语尚未装入 dev36。第 28 行已加第三块再重标度、sink 与分子对照。当前 606 项 CPU 测试通过 604 项，跳过 2 项。5c 及统一验收沿用 PLAN v1.8，不发单批。

## 12 月 17 日 15:34 · 第 5b 批

[第 39 行](range-39.md)两模型的正式入口、独立测量和带载均已退出，最后 vxl36 的归档摘要、工具、制品、审计及释放见 [队列](queue-state.json)和[回执](vxl36-review.json)。第 8 行当前无 PCP 路径。[第 26 行 dev37](build-dev37.json) 的计算与读者已进入产品，下一步接入验证工具，核四镜像离线预检，依次 Qwen4 和 V4.1。先检查队列 current_window 和远端归属。后续为 28、33、35，再接 5c。旧窗口不因报告变更重跑。

## 第 5b 批，12 月 17 日 17:41

[第 26 行](attention-destination.md)和[第 28 行](attention-key-mass.md)双模型双入口、独立测量和带载均已收尾，最近 vbl38 两卡释放。其关停告警保留。各制品的具体证据查 [汇总](gates.json)。第 8 行缺 PCP 恢复路径，按部署保留缺口。

[第 33、35 行](attention-partitions.md)共用 dev39，只读观测 qatt39 后 vatt39，核实当前队列和窗口归属，禁止自动接续。相同位置下先核对真实输入和重复稳定性，再判断跨形状首差。仅限蓝区 TP2，不得作为 TP8 工具。下一组为 5c，视觉要核对本地编码结果缓存和读者，通信要区分本秩 INT8 往返、三值和内建量化。第五批后按 PLAN §4.4 审查统一原语及安装依赖。

## 12 月 17 日 18:16　5c 视觉与通信

[第 33、35 行](attention-partitions.md)的三个只读窗口均已归档，最后为 vatt41。复核 124 卡 2/5 健康空闲，未见本任务控制器和守卫，/home 余量 80.38 GiB。最新工具、制品和原件摘要见[队列](queue-state.json)。自动接续保持关闭。

下一步为 Qwen4 真实图片输入与只读选点，随后 V4.1 视觉与通信。先核[无插件预检及边界](visual-entry41.md)。旧控制插件启用受审批拒绝，不得沿用原脚本启动，未解决安全边界前不签发试验许可。保留视觉 20 与文本 20 各自证据，34 需真实加数和构建对照，38 需按目标栈分别确认算法和 ABI。现场拓扑不提前改变，统一原语验收按 PLAN §4.4。

## 12 月 17 日 19:02　dev43

最后的 vvis43 已完成并归档，守卫已退出，卡 2、5 复核空闲。两款模型均已采集[停机前的只读 Worker 证据](visual-discovery42.md)，四份[无设备预检与逐行关联](field-readiness43.json)已完成。不重复启动 qvis42、vvis42、qvis43、vvis43。保留原生停机告警。

下一项核对第 38 行通信分派及用户入口缺口。未解决[暂停归属、缓存证明和授权边界](native-pause66.md)前，禁止启用旧控制插件或重启受控窗口。视觉激活、真实消费、恢复与带载仍待验。继续按 [queue-state.json](queue-state.json) 最后写入的 handoff 核对，不自动开窗。

## 12 月 17 日 19:15　只读组与通信

[dev43 八进程只读组](cpu-dev43-readonly.json)和[四栈通信器调用边界](comm38-routes.json)已归档。无新增设备窗口。保留未启用 dcatpfi_service 的限制。当前无法取得正式受控注入和清理证据。切换账户后先核对队列、现有服务和[引擎最小例外](native-pause66.md)的明确决定，不因已有旧插件制品或空闲卡位发起重试。

## 12 月 17 日 19:21　5c 接续点

先看[带历史门禁的核对记录](checkpoint-dev43.md)。19:21:06 只读复查 124，卡 2、5 健康均为 OK，无计算进程、无本任务控制器或容器，/home 约余 80.25 GiB。未开新窗。

[gates.json](gates.json)已按更新后的两张 Markdown 表离线重放。[逐项核对文件](field-readiness43.json)含各历史部署的变体、机理、制品和门禁。历史 7 项通过的独立变体为 Qwen4 29 个、V4.1 26 个。V4.1 第 18、30 行三变体保留双入口通过和带载分段证据。下一次先核对负责人关于控制例外或等价框架接口的决定。未解决前不发新许可。

## 12 月 17 日 19:36　两套 DP2 只读适配

[dev44 检查记录](dp2-readonly44.md)列出源码、制品、原件与未覆盖项。末窗 vvis43 无变化。DP2 只读在安装版复核，正式控制仍关闭。后续按实测 TP、DP、EP 和每步路由来源核对 7、13、38。现场 1214 的元数据及实际组待核。5c 视觉与通信正式设备验证仍受原有暂停接口和开窗条件限制。

## 12 月 17 日 19:49　四栈 DP2 无设备检查收尾

[四栈](dp2-stacks-dev44.json)、[双组回放](replica-routes-dev44.json)、[两模型清单](replica-scope-dev44.json)与[适用说明](dp2-readonly44.md)已核对。临时容器已回收，末窗 vvis43 保留。转入两阶段控制与远端专家离线反例。无 1214 确切来源和 revision，1017 本地比对目录没有权重索引。

## 12 月 17 日 19:57　dev44 两阶段离线回放

[核对记录](dp2-readonly44.md)、[双引擎反例](dp2-cycle-dev44.json)、[CPU 回归](cpu-regression-dev44.json)及 [1214 待核项](v41-1214-check.json)已更新。前一组双 TP 实验工具固定在 7e375f2a。当前回放目录为 .codex-tmp/cpu-dp2-dev44/followup，使用原 dev44 隔离安装。未开新窗，vvis43 保留释放回执。正式控制等待可以证明调度线程持有暂停、缓存失效及恢复的路径。先核负责人接口决定和现场只读身份。保持 5c 先 Qwen4 视觉、再 V4.1 视觉与第 38 行，入口条件未具备时不发设备许可。

## 12 月 17 日 20:13　dev45 修正和后续衔接

[修正与同输入对照](dp2-readonly44.md)及[四栈](dp2-stacks-dev45.json)已核，临时容器全部回收，20:13:04 核 /home 可用 86,051,590,144 字节。未开设备窗口。后续在同一 5c 中补双入口快照阶段、缓存和恢复证据。ModelScope 社区候选 39869eb7928963ce70bdc3ac385f30c7f87dac85 的 4 份元数据已在 124 独立目录校验，未确认 .88 来源，未拉取权重。转入双索引比对，保留 1017 参考及原表。

## 12 月 17 日　dev46 双 API 进程和元数据检查

[复核及原件入口](multi-api46.md)。无活动设备窗，未启用插件。dev46 模拟的两个 API 和两个引擎分别为独立进程。三种部署 26 组拒绝反例通过。124 仅保留 1214 公开候选的四份元数据。已核四栈 CLI、缓存和恢复分类。接续双入口回执的离线正负例，特别是跨阶段、重复确认、前端和引擎缓存的清理次数。未证明调度线程归属时不接续设备切换。

## 12 月 17 日　dev47 多入口回放

[双入口、视觉缓存和专家布局](multi-api46.md)已归档。dev47 使用 CPU 进程和合成切换回执，未获得控制权。归档程序最初将引擎键映射与数组直接比较，已按引擎编号核对原件中的有序成员。继续 DP2 专家只读诊断，不改变原分派或开放注入。

## 12 月 17 日　dev48 蓝区 DP2 × TP1、EP2

[开发拓扑和断点](blue-dp2-tp1.md)及[逐行范围](q4-tp1-scope48.json)。提交 4ed3d85f2fd0a93fd86efd291b7cd7d5af688f4c，固定 wheel 860cc0031b71416947030ea952803f54600fd916a3d5e9e01b56a6c608b041a6。CPU 与 Qwen4 A2 无设备检查完成，首次归档的输出交错已按原件复核。无活动设备窗口，未用服务插件。末次设备验证仍是 vvis43，未重复启动。继续 5c，在允许新窗口前只做离线、只读准备。保持原有审批。下个合法蓝区开发窗先确认 124 卡 2/5 健康、实际控制器及隔离、主机内存和磁盘，原生 Qwen4 W4A8 无注入核对 TP1、EP2、非 SP、两 API 和两引擎。未获调度归属和恢复证明前不试写。

## 12 月 17 日　dev49 只读配置复核

[专家配置和接续条件](blue-dp2-tp1.md)已核。源提交 `8ab19e4733fc574260f3f1d12808dd20ae1ed434`，wheel SHA256 `fad30c228b144c9019cc98d626ef470b7ff467de3efdac1a87a7ef76cdaa4be4`。保留 dev48 的 124 无设备原件。此节点的 dev49 证据仅含离库安装和 CPU 检查。第 7、13 行还需真实分派及消费者，限制和下一合法设备窗口不变。未排自动任务。

## 12 月 17 日　21:15:57 四栈回收检查

[dev49 四镜像记录](dp2-stacks-dev49.json)已完成独立预检和回收。[适用范围与下一步](blue-dp2-tp1.md)见末两节。CPU 读取 74 份模拟配置，未加载模型，未创建通信组。两套 V4.1 用 1017 参考配置。工具回归 786 项通过、2 项平台跳过。原件在 `.codex-tmp/review21/`，回收检查为 `dev49-static-closed.json`。无设备控制器在跑。最近设备窗仍为 vvis43，已复核本地 evidence.tar.gz 摘要、release.json 和 guard_ended。设备与控制的授权条件保持原状。

## 12 月 17 日　dev50 视觉读者

[对照与复测清单](visual-readers50.md)。源提交 `7db7beeaecf6988a77720b519d7c3b07e4861116`，wheel `629c35bb3a75ecc214339f34dc762f988b7bc11b2a98bef9eef34b88a9417213`。CPU 完成请求槽和缓存读者反例。dev49 镜像和 vvis43 历史身份不变。下接双入口停流和分引擎回执、7 和 13 的跨组有效行与 38 的通信证明。仅离线及 CPU，不启控制或开设备窗。

## 12 月 17 日　dev50 双入口与切片

[5c 离线复核](dp2-edges50.md)已关联四栈、双入口、120 份切片、通信算术和 CPU 检查。开发分支未更换制品，未启动新设备窗。新增第二组独立 TP 序列测试后，813 项中 811 项通过，2 项平台跳过。历史分片工具的临时文件替换首错与复测见回执。下一步核双引擎提交后迟到和跨组表决、按成员独立编码的第 38 行数值对照。旁路 side-native-scheduling-38-20261217 的 17 份文件已核。下一合法窗口先 Qwen4 真实权重 DP2×TP1、EP2 原生只读冷启。在线控制仍缺引擎归属、排空、条件释放和全组完成。

## 12 月 17 日　卡 2、5 的专用实例与首窗断点

当前分支 `codex/blue-v11-contracts-20261207`，从 `ecd4ed83` 接续。沿用[dev50](build-dev50.json) 及[无设备镜像检查](static-q2-dev50-dp2-a.json)，采用原生 vllm serve、Worker Extension、只读发现 Middleware。专用实例由测试器独占请求。授权限 124 指定卡，人工逐窗管理，不启旧插件，不改框架，不开放管理端口。优先核蓝区 Qwen4 W4A8 DP2×TP1/EP2；黄区拓扑仍独立。DP2 不能替代 TP SUM。

[qdpc50 首错](cold-qdpc50.json)在两个 Worker 的 PLE 主表注册。HCCL 建组后尚未推理。已复核全文件 SHA、两卡空闲、守卫退出及释放。保留原件 `.codex-tmp/dcat-blue-1215-service-qdpc50/evidence.tar.gz`。定点复测 qdpc50b 从北京时间 22:12:49 开始，截止 23:12:49。只改变该容器私有共享内存预算与记录。当前控制器、制品和身份读 [queue-state.json](queue-state.json)。对应目录为 124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-<窗口名>`，看 bounded.jsonl、device/trial.log、state.json、release.json、files.json 和 after.txt，已有守卫只接续监看。由本窗控制器回收，核实 guard_ended、容器和卡位后再归档。状态未知时隔离，不重发。

### 22:23:56 复验完成

[qdpc50b 已归档](cold-qdpc50b.json)，[首错、停机告警与下一步](cold-dp2-50.md)。守卫退出，两卡无进程且健康，不再监看旧控制器。dev50 安装后只读回执确认每个引擎 5 个请求，未开放写入。保留输入和旧退出参数，下一相容窗核原生退出、首次解析和专家实际分派。禁止重复开 qdpc50 系列原窗。

### 12 月 17 日 22:51:46　qdpc51 已归档

分支 `codex/blue-v11-contracts-20261207`，在测制品来自 b2c07db0af16824cc40a4ab1703f21648746b409。读 [queue-state.json](queue-state.json) 的 handoff.latest_verified 和 [实测报告](ep-qdpc51.md)。两侧均 42 步、共 10 个请求。每份校验用的镜像、模型、输入、日志、守卫及原件 SHA 见 [cold-qdpc51.json](cold-qdpc51.json)。原件 SHA256 为 `0129f0f821fdc96619d44a34e880cb04ea720f409aaee74f72e3ca60f0b28b1e`。22:52:06 已确认卡 2/5 健康空闲，容器、守卫和监听均已释放。勿重启旧窗口或自动续跑。

下一步沿 5c 先核专用实例双引擎切换的原生接口和实际证据。测试器独占业务，不启旧插件、不改框架。对两组回执分别核身份、排空、缓存处理、恢复与审计。缺调度线程同代控制证明时拒绝写入，继续处理原生能力与逐步证据。控制接线具备后，逐窗复查占用、健康、时间和磁盘，按身份隔离旧原件。

### 12 月 17 日 23:16:33　qdpc52 已释放

见 [首层实测和未通过项](ep-qdpc52.md)、[离线判据](engine-source52.md)。输入源 a8a57a9396469864fc8150b84de9c5226ccaa21c。守卫结束，卡 2、5 均健康空闲。没有自动接续。既有原件在 `.codex-tmp/dcat-blue-1215-service-qdpc52/evidence.tar.gz`，摘要 `c6c433f6454d1790c0deb28c31c200fdd78174dad77d351f38e59aaba69e8769`，不可覆盖。10 次请求、每侧 42 步、两 Worker 正常退出。第 3 步起的 COLD_EP_PROBS_CHANGE 已归档。第一层 AllGather 的业务权重均有限，仍有 9 个混合步缺逐行对照。按影响范围补业务原位与合并读者的只读证据。控制路径缺同代引擎授权，禁止改门禁、启旧插件或改框架。

### 12 月 17 日 23:38:17　qdpc54 已退出

[本窗结论及原件位置](ep-qdpc54.md)和[安装回放](replay-qdpc54.json)。源提交 `e7f51b0094bc94017f97b2ac20db32663243dcc1`。守卫 PID 3928002 已结束，未停止其他实例。23:44:30 卡 2/5 健康空闲。0 个活动窗口，禁止自动接续。10 题、两侧各 48 步、无注入。严格审查第 3 步首次报 COLD_EP_PROBS_CHANGE，逐行差异只在占位 NaN。业务 2,080 份权重和 1,040 份回传已单列。原件 `.codex-tmp/dcat-blue-1215-service-qdpc54/evidence.tar.gz`，SHA256 `be0075efb4dc27ac6d13c87b904ed2a88415dc258fda487a8fb9da4b85f4c6fc`。

继续 5c。保留 Qwen4 视觉 → V4.1 视觉 → 第 38 行的顺序。DP2 试验先完成有效位置、跨引擎归属及受控恢复接口。正式写入受 [EngineCore 原生接口](engine-source52.md) 限制。先核是否已有可供双方使用的同代准备和释放接口，再做离线负例及新制品核对。不得直接放开 Controller，禁用旧服务插件，未获授权不得改框架。不要重跑本窗或把停服当作 clean。

### qdpc54 离库复核

读证提交 `1a53429dd91da6a2bf8fd9d58393c693a5bf431b`。补充[第 7 行反例和复核命令](ep-qdpc54.md#第-7-行超额路由的反例和可复核命令)。全组有效域不能替换成两个本地集合，分算会漏 12 条并误选 6 条。空载一侧实际持有 99 个预测超额坐标。保留严格批次失败和[控制器拒绝](controller-qdpc54.json)。回放覆盖 7 份报告，不新增设备结果。当前无活动实例，继续等待同代控制接口的明确处理方式，禁止绕过权限或再次启动已完成的只读窗口。

### 12 月 17 日 23:57:16　四栈 dev54 预检已回收

[四份安装报告和版本差异](dp2-stacks-dev54.md)均已复核。没有新设备窗口，守卫、推理服务、静态容器均未在运行，两卡正常空闲。最新设备原件仍为 qdpc54。保留 5c 排期和专用实例方向。下一项为按同代调度接口重新核实控制条件，在取得可用接口之前保持拒绝。无须再运行相同的静态检查。

### 12 月 18 日　dev55 已完成四镜像离库预检

源码提交 `8de72088a2b76078abaa4c8f6c66235a19b8242e`。[构建身份](build-dev55.json)、[四镜像索引](dp2-stacks-dev55.json)、[控制与选点](dp2-switch-dev55.md)已保留。轮包位于 `.codex-tmp/artifact-dev55/`，四份静态日志位于 `.codex-tmp/review21/`。最近一次实机仍为 qdpc54，实装 dev54，已释放。09:52:55 北京时间确认 124 无本任务控制器、静态容器和验证窗口，/home 余 79 GiB，2、5 健康，卡 2 有 ATK，卡 5 空闲。未停止其他业务，未自动续跑。

接续点为 5c 专用 DP2 双引擎控制。按[接口差距](engine-review-dev55.json)先核可用的调度线程凭据与双侧完成，若需新增引擎接口先报负责人。全组许可和局部身份核对须同时保留。然后检查卡位、资源和新窗口身份，走原生启动、视觉正式双入口、全组恢复与缓存证明。不得重开已归档的 qdpc54 或将 CPU 回放登记为实机。继续保持 Qwen4、V4.1 视觉和多成员 TP 第 38 行顺序。

## 12 月 18 日 10:21 北京时间 · 5c 专用 DP2

原生双引擎正式路径首窗 `qdpi56` 已启动，限 3600 秒。制品提交 `f00af664675dc0aa1a920347470e0cafee10ff10`，校验见 [dev56 构建记录](build-dev56.json)。实况及截止时间按 [queue-state.json](queue-state.json) 查。远端目录为 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qdpi56`。启动时守卫 765950，窗口进程 801585。在 `bounded.jsonl`、`device/trial.log`、`device/state.json` 和各操作回执中核对。卡 5 ATK 人工复核回执另存 `manual-atk-9b1e8a90fb29.jsonl`。收尾先取证、核对各侧空闲和缓存、守卫退出、临时实例及端口释放情况。任何不明状态只对账和隔离，禁止重复启动、单边重发或以停服代替恢复证明。

## 12 月 18 日 · 5c 视觉与配对对照

按[专用实例的逐项结果](dp2-dedicated56.md)续接。qdpi56 未写入，qdpi57 已验证两引擎。vdpi58 未占设备，vdpi58b 已验证 V4.1 小样。各窗口证据在本地 `.codex-tmp/dcat-blue-1215-service-<窗口>/evidence.tar.gz`，同目录 evidence.json 保存校验摘要。先核 queue-state 的当前窗口和远端租期，再看远端同名窗口目录的 bounded.jsonl 和 device。qdpn57 仅复用 qdpi57 的真实制品做 8 组配对无写入对照，未发许可。开启和结束记录按 queue-state 核实，禁止重发。新守卫核对**实际上传文件**的相对路径和摘要，保留旧副本摘要作历史依据。后续在相容窗口验证现场单 API 双引擎的控制，TP1 不替代第 38 行。

## 12 月 18 日 · 单 API 验证

qdpn57 无写入对照已结束。[配对结果](qdpn57-paired.json)与 [dev59 首次守卫记录](dp2-dedicated56.md)已留存。qapi59 无设备目录。续接时以 [queue-state](queue-state.json) 的 current_window 为准，先核 124 占用和守卫。仅当其他验证释放后手动续接原输入，保留首阻。输入 SHA256 为 `a489733b3f9bbf09b4f181d91e97a8f936cbbba6fca360d77964de8c93500934`。并行准备第 38 行真实 TP 成员的调用与消费取证。

## 12 月 18 日 · 单 API 收尾及 TP2 通信

qapi59b 已完成，见[归档索引](dp2-dedicated56.md)。检查第 38 行时使用 [dev60](build-dev60.json) 的专用只读诊断，按 qtp60、vtp60 顺序分别复核实际收发及读者。首先读 queue-state 的 current_window，核同名远端目录的 bounded.jsonl、device 下的 discovery-startup、discovery-final、release 和 state。结束后查 files.json、端口、容器、守卫和卡位。无当前窗才可手动安排下一项。通信数值、Native 符号与注入资格分列。冻结前量化八行的目标清单及重载证据按 PLAN §4.4。

## 12 月 18 日 · 第 38 行 TP2 复核

qtp64c、vtp64 正式双入口及 qtp66m、vtp66m 独立测量均已结束，守卫已撤销，无在途请求和设备续跑。见[原件及证据边界](communication38.md)。先看 [queue-state](queue-state.json) 的 current_window 和 handoff.dev66。8 份首步 HCCL 设备操作已与收发指针、原调用、消费对齐，不需重开相同测量。接续先核双引擎、各自 TP 组和分散归约的适用性，保留真实符号与 Native 变体缺口。随后按 PLAN §4.4 做全位置清单、同代绑定和原生重载对照。未取得现场或正式资格。

## 12 月 18 日 · 第 38 行双引擎适用性及冻结前准备

[dev67](build-dev67.json) 从 4d2dc604 两次干净构建一致。[离库复核](cpu-dev67-installed.json)仅安装 wheel，隔离 Python 和测试夹具，9 项通过。覆盖实际产品的只读选点及分组回放，框架和通信仍用 CPU 模拟。未给 DP2 TP2/TP8 写入资格，现场 .88 的补丁及有效分支仍需核实。当前没有设备窗。下一项按 PLAN §4.4 处理量化八行九变体的全位置声明和实际绑定。预生成的候选不能用于替代实测许可，第 2、21 行先做无写入原生重载对照。

## 12 月 18 日 · §4.4 全位置绑定

[dev68 包缺件](dev68-first-error.json)曾阻断，保留首错。dev69 从 61c3a128 两次干净构建一致，见[清单对账与只读安装测试](projection-inventory.md)。目录逻辑可见性和写入安全分列。接续先核 Qwen4 原生无故障重载、逐分片派生状态与重新绑定。不能用旧单点、V4.1 小样或公开候选填现场结果。无活动设备窗，先核队列。

## 12 月 18 日 · 原生重载对照

[首错与判据](decisions.md)已记录。qreload70 两秩的选点在重载前拒绝，原件 `f447d60c0476c48fdb528bff41f149acba9a440d00189a8684044ef889480fc9` 已核，两卡和本窗守卫已释放。dev71 先验目标镜像的模型配置转换，再单独验证 TP2 无注入重载。按队列 current_window 确认实际设备状态，不重开 qreload70。未通过原生恢复的 2、21 不开放全位置持久写入。第 40 行默认完整 KV，旧单 K 结果只供独立变体使用。

### 12 月 18 日 15 时 39 分 · qreload71b

本次原生重载对照[首错](qreload71b-first-error.json)及[决策](decisions.md)已存。原件在本工作树 .codex-tmp/dcat-blue-1215-service-qreload71b/evidence.tar.gz，SHA256 为 c1e25a5a78ed97c77530f25a7c8d26a1ee2020c59ffc04b92c603b8ae882606c。守卫结束，控制器与专用容器退出，两卡无进程。下次按 queue-state.json 核实活动窗口。dev72 定点核有效配置、W4 实际存储范围、无故障重载、再绑定与恢复。旧实例不重发。生产端多读者适配在隔离的开发代码中验证，未给普通用户开放。

### 12 月 18 日 15 时 59 分 · qreload72 已关闭

控制器 494372 和本窗隔离均已结束。双秩原生重载报 SDMA 507001，状态隔离到容器退出。[原件索引](qreload72-first-error.json)对应 .codex-tmp/dcat-blue-1215-service-qreload72/evidence.tar.gz，SHA256 为 23c5604ff33d315c1574f5615dcfd5c1b13327e356b45266dbb238ad9ebfbe48。禁止把停服当恢复。持久项见[范围记录](projection-inventory.md)。下一步先查 queue-state.json，独立验证 QSA 生产端五变体，无自动续窗。

### 12 月 18 日 16 时 19 分 · qprod73 已关闭

先核 [queue-state.json](queue-state.json)。控制器 632637 已结束，退出码 0，实例已移除，隔离已撤销，ATK 停止数 0。两卡健康、无计算进程和设备句柄。原件 .codex-tmp/dcat-blue-1215-service-qprod73/evidence.tar.gz，SHA256 为 630f4dd3d01aa88488e06ffd4a02af7ca5f75c6edbd301106732f6fc89632a15。见[审查](qprod73-review.json)、[对照](qprod73-control.json)及[第 72 版独立首错](qreload72-first-error.json)。生产端五变体 10/10，限 QSA 所选分支。下一个动作是为两个读侧变体接入已绑定的同一组物理路径，保持无自动开窗。

### 12 月 18 日 16 时 45 分 · qprod74 关闭

双入口 4/4。控制器 802931 结束，退出码 0，实例移除，卡 2/5 无句柄和计算进程，健康正常。隔离撤销，未停 ATK。原件 .codex-tmp/dcat-blue-1215-service-qprod74/evidence.tar.gz，SHA256 为 56ede5470afde0599563524f71acdf0937a7cdb4693b1c4f123b6fffeb4b3339。见[审查](qprod74-review.json)及[许可前对照](qprod74-control.json)。dev75 输入已另封，先看 [queue-state.json](queue-state.json) 及远端实际状态，不重复启动。第 2、21 行仍受 qreload72 无故障重载首错阻塞。

### 12 月 18 日 17 时 06 分 · qprod75 已归档

守卫 922856 从 16 时 48 分 35 秒运行至 17 时 02 分 37 秒。实例退出 0，卡 2、5 健康且空闲、无句柄，未停 ATK。原件 `.codex-tmp/dcat-blue-1215-service-qprod75/evidence.tar.gz` 的 SHA256 为 95739f66106251744dabe95bca44fc5943e11d77b728028364f0829f081e449c。见[双入口与读边](qprod75-review.json)和[同题首差](qprod75-contrast.json)。后续 qprod75p 是同序原生无扩展对照。先核 [queue-state.json](queue-state.json) 和实际守卫，不得重复启动。第 31 行分组专家仍在开发，尚未试写。第 2、21 行保留 qreload72 限制。

### 12 月 18 日 17 时 22 分 · qprod75p 无扩展对照结束

17 时 07 分 47 秒至 17 时 21 分 08 秒，守卫 1104516 已结束，14 组完成、退出 0、容器已移除。卡 2/5 健康、无设备句柄和计算进程，隔离撤销，未停 ATK。原件 `.codex-tmp/dcat-blue-1215-service-qprod75p/evidence.tar.gz`，SHA256 为 c4222120b10c015fc55bcab3d08e235db537cdbecd6c08f26254c2da1826defe。见[同序对照](qprod75p-review.json)。dev76 已按 9e97c759 构建，下一项第 31 行 W4 专家分组读边。启动前须核对 [queue-state.json](queue-state.json) 与守卫，不自动接续。持久写未开放。

### 12 月 18 日 17 时 37 分 · qprod76 已隔离并退出

守卫 1280149，17 时 23 分 51 秒至 17 时 34 分 55 秒，实例已移除，两卡正常且没有句柄、计算进程，隔离守卫结束，未停 ATK。归档 `.codex-tmp/dcat-blue-1215-service-qprod76/evidence.tar.gz`，SHA256 为 0ec9da2e24b0b7da8573fc53ba57144108f83cbef583a92a973989cf293582de。[原件定位](qprod76-first-error.json)两秩同一 GMM2 后验失败，故障无恢复回执，禁止沿用旧身份、重复 clean 或自动重试。下一项为独立零改写输入读回核对。开窗前查 [queue-state.json](queue-state.json) 和远端守卫。

### 12 月 18 日 17 时 57 分 · qprod77r 只读结束

守卫 1423852 于 17 时 45 分 27 秒至 17 时 56 分 18 秒运行。两秩无注入，四个检查点均空闲，实例已释放，守卫退出，未停 ATK，卡 2/5 健康且无句柄和计算进程，/home 剩余 76 GiB。原件 `.codex-tmp/dcat-blue-1215-service-qprod77r/evidence.tar.gz`，SHA256 为 94aa2ad2890b507b8147578f6d9ab95ce9e1a4b3bf451cb0d81c31aea280d660。[汇总](qprod77r-review.json)显示 80 次 W2 原生调用后的码区有变化。下一项 dev78 对第 31 行真实读边定向修正，重新核实装与双入口，禁止复用旧绑定。见 [queue-state.json](queue-state.json)。

### 12 月 18 日 18 时 28 分 · 结束 qprod78b

守卫 1759368，18 时 13 分 36 秒至 18 时 26 分 49 秒。原件 `.codex-tmp/dcat-blue-1215-service-qprod78b/evidence.tar.gz`，SHA256 ec2199b4eaadc3ee7cd0de903bf44905d18c8fcb4675fc5feada560d80f0d4fd。两入口完成，退出 0，实例已移除，未停 ATK，两卡 OK，无句柄及计算进程，/home 余 76 GiB。前一窗 qprod78 [资源检查失败](qprod78-prelaunch.json)。下一项 dev79 的 6 个临时变体，开窗状态以 [queue-state.json](queue-state.json) 为准。第 2、21 行继续保留 qreload72 的 507001 首错，未恢复持久写入。

### 12 月 18 日 18 时 47 分 · qprod79 释放

守卫 1886791，18 时 29 分 44 秒至 18 时 47 分 43 秒。12 次完成，退出 0，实例已移除，未停 ATK。卡 2、5 健康且无计算进程或句柄，/home 余 76 GiB。原件 `.codex-tmp/dcat-blue-1215-service-qprod79/evidence.tar.gz`，SHA256 481a1d888e151e01f8908b3895c7dcb16913e94f314e8a3b4a5499599ad17df5。[分项回放](qprod79-review.json)与 dev80/81 [V4.1 投影进度](projection-inventory.md)分开。下一项为 qprod80p 同题对照。按 [queue-state.json](queue-state.json) 查当前活动窗口，禁止重复开窗。原生重载验证及 V1 实例适配仍待做。

### 12 月 18 日 19 时 07 分 · 无扩展对照已释放

qprod80b 守卫 2073135，18 时 54 分 32 秒至 19 时 07 分 22 秒，完成 14 组，退出 0，实例已移除，未停 ATK。双卡健康，无句柄和计算进程，/home 余 76 GiB。原件 `.codex-tmp/dcat-blue-1215-service-qprod80b/evidence.tar.gz` SHA256 a0ece778b0b601cc74bc1b9b8828e2ac6ca4dd935051d07887dd94573e20fa8a。前次 qprod80p 资源拒绝单列。第三位差异在无扩展时双向可见，第 20 行首位变体未再见。[对照回放](qprod80b-review.json)。[当前状态](queue-state.json)查 qreload82 重载诊断，先核控制器和实例归属，不重发或叠加。V4.1 查询与索引投影独立接线。

### 12 月 18 日 19 时 21 分 · qreload82 失败后隔离退出

守卫 2188824，19 时 09 分 33 秒至 19 时 21 分 24 秒。原件 `.codex-tmp/dcat-blue-1215-service-qreload82/evidence.tar.gz`，SHA256 b98b1e843adf07ed4a8a5306d756bfc881645117f0faf0d86a5a87776736903b。两秩设备同步错误 507001，详见[回放](qreload82-review.json)。故障写入 0，完成 0，隔离后移除实例，释放退出码 0，未停 ATK。复查双卡 OK、无计算进程和句柄，/home 余 76 GiB。禁止按原样重开。后续先核 [queue-state.json](queue-state.json) 中的 vprod83，按实际状态监看或核预检。持久权重另查最后一次成功同步后的区间。

### 12 月 18 日 19 时 28 分 · vprod83 已隔离并释放

守卫 2302330，19 时 25 分 09 秒至 19 时 28 分 20 秒。原件 `.codex-tmp/dcat-blue-1215-service-vprod83/evidence.tar.gz`，SHA256 1d904fd1a33bec0f7a20345f2cc2d5f565ee418b174cd0cc0136548455c52da3。两个 Worker 同报 D032_V1_LOCAL_MAP，清理回执不足。隔离退出 -15，完成 0，实例已移除，守卫结束，未停 ATK。2/5 健康空闲，/home 余 76 GiB。下一步验证解码子批与调度轴的映射，过负例后以新制品按影响范围补测。重载持久写继续冻结。

### 12 月 18 日 19 时 41 分 · vprod84 结束

守卫 2379891，19 时 37 分 41 秒至 19 时 41 分 13 秒。原件 `.codex-tmp/dcat-blue-1215-service-vprod84/evidence.tar.gz`，SHA256 e3f28befe8e178af7051ae92fd1055f2101ff6ee57de3fee8f7e55d8ca6f0944。终态 FINISHED，12 项，释放退出 0，实例移除。审计及 completed 先完成，随后 EngineCore 收到 SIGTERM，API 输出线程报告 EngineDeadError，resource_tracker 提示退出时有 4 个共享内存对象待清理。未取得退出前主动释放这些对象的证明。未停 ATK，双卡健康、无句柄和计算进程，/home 余 76 GiB。下一步按 [queue-state.json](queue-state.json) 只接续一次 qreload85，禁止重复开窗或在失败实例改走快照。

### 12 月 18 日 19 时 58 分 · qreload85 已隔离释放

守卫 2428870，19 时 45 分 06 秒至 19 时 57 分 53 秒。原件 `.codex-tmp/dcat-blue-1215-service-qreload85/evidence.tar.gz`，SHA256 73c6be2daffa4d05d780443192c3b8257435379cd99ab99b0837c2287d4742aa。[两秩证据](qreload85-review.json)锁定 554 路由专家 w13_weight 写回前后，507001，故障注入零次。控制退出 5，未恢复业务，实例移除，释放退出 0，守卫结束，未停 ATK。卡 2、5 健康且无句柄和计算进程，/home 余 76 GiB。禁止再次排这次重载。接续 [queue-state.json](queue-state.json) 的新实例快照验证。

- 12 月 18 日 qprod86 已结束并释放，归档 `0a00079183e90add69dcb74978aa56ec95cf7f683aa81caf5cca25d98bd2f765`。见[逐位置恢复](qprod86-review.json)与[同题差异](qprod86-off.json)。下个实例 vprod86 沿用相同 wheel，先做[小样预算核对](vprod86-budget.json)和独立镜像预检。实际进度以队列为准，不重开 qprod86。

- vprod86 已于 20 时 19 分正常退出。归档 `61b76c13af2a73a887d4654f41c6348ec7368356463eeeb6c2fc26df7e2c5b37`，守卫结束且 2/5 正常空闲，无 ATK 停止。第 2、21 行六投影 4/4 的[证据](vprod86-review.json)限 0.32 四层小样。下一步是 §4.4 写前容量与全组证明，按真实分支处理专家差异。

- qprod87 正常结束，守卫 2721547 已退出，实例已移除，2/5 健康且无占用，/home 余 76 GiB，无 ATK 停止。原件 .codex-tmp/dcat-blue-1215-service-qprod87/evidence.tar.gz，SHA256 5542093ae395f09c8ed046830ea7df341c411ab13d0c163113a426735aa3825e。[逐区](qprod87-review.json)与[输出](qprod87-off.json)分列。vprod87 已封装，实际进度以队列为准。

- vprod87 守卫 2847043 已结束，归档 SHA256 d0e26155db9d62100cae0b095934eba6e4bb7bbd3351413995dbe1f8163983aa。两卡 OK 且空闲，/home 余 76 GiB，无 ATK 停止。卡 5 上其他任务自行退出后才开窗。[退出告警](vprod87-shutdown.json)在业务验收及退出确认后单列。保持下个共享专家观察为无试验许可，所有后续持久扩围须先核全组分配顺序。

- vprod88 只读已结束。守卫 2890971，原件 .codex-tmp/dcat-blue-1215-service-vprod88/evidence.tar.gz，SHA256 6064c535d11e29d26a1429cac6c7a10e3a2500b1ea8c7d014c3bd3f387e724fa。卡 2/5 退出后无句柄或计算进程，健康正常，/home 余 76 GiB，未停止 ATK。[回放归属](vprod88-review.json)与[关停日志](vprod88-shutdown.json)已保存。续接同代全组容量检查，参见 queue-state.json。

- qprod89 停在无设备预检。实际输入、check/state.json 及 check/precheck.json 摘要保存在 queue-state.json 的 handoff.dev89。未启动实例。使用修正只读回传成本的 dev90，先 Qwen4 再 V4.1，手工开窗。qreload85 首错保持关闭诊断。

- qprod90 已结束。守卫 2985798，原件 .codex-tmp/dcat-blue-1215-service-qprod90/evidence.tar.gz，SHA256 6d1a22c8f535086c399b0f1592bb34b2d6133d87586d11ddabcf19d4719ae7b1。2/5 均 OK、无句柄、无进程，未停止 ATK，/home 余 76 GiB。当前进度查 queue-state.json，vprod90 复用 dev90，dev91 共享专家为独立后继改动。

- vprod90 已收尾，守卫 3113535，原件 .codex-tmp/dcat-blue-1215-service-vprod90/evidence.tar.gz，SHA256 c30156bb47e21a55c4e165097958d697d83ab3cfc607ea6723e98f87328d6148。20/20 请求完成，零在途，逐秩 idle。退出码 0，容器移除后两卡无句柄和计算进程，健康正常，/home 余 76 GiB，未停止 ATK。引擎退出后出现 resource_tracker 的 4 对象警告，无 EngineDeadError。下一步 dev91 局部共享专家，检查实际逻辑与物理读者，未读项分别记录。

- vprod91 已收尾。守卫 3185311，原件 .codex-tmp/dcat-blue-1215-service-vprod91/evidence.tar.gz，SHA256 d14ebf5a3c089004dcdccda18e484979eaf4710c151396d65520e7d73c7f7ccc。预检时卡 5 的 ATK 在启动前已退出，无守卫停止记录。20/20 请求完成，双秩 idle。见[关停审查](vprod91-shutdown.json)，管理器停止后共享内存回收警告保留。容器移除，卡 2/5 均 OK，释放检查时无计算进程及句柄，/home 余 76 GiB。未干预其后出现的 PTQ 映射。续接 W4/W8 路由专家持久操作数及实际可恢复边界。

- dev92 在提交 63545c36 完成 CPU 与离库安装检查。核对 qreload85 写入前的字段，不追加重载诊断。见 [重建核对](qreload85-reconstruction.json)。无在跑设备窗。下一步先检验显式选择的 W13 尺度、真实分片和消费，再按可恢复范围上卡。保留全范围拒绝和历史无覆盖项。

- qprod93 已结束，守卫 3474660，原件 .codex-tmp/dcat-blue-1215-service-qprod93/evidence.tar.gz，SHA256 19220060d0425e052f6dfc925c65f24f9e41022e72001bad400b54c437669d53。按授权核实后停止卡 2、5 各一个 ATK 容器。首错见 [回执](qprod93-review.json)，完成 0 项，启动失败退出 3，未注入，容器移除，守卫结束。设备复查健康，无句柄和计算进程，/home 余 75 GiB。其后出现的 PTQ 映射须再次核实。下一步校验 W4 额外保护字段和限定范围读回。

- qprod94 和 qprod94b 均已结束。qprod94b 守卫 3708652，原件 .codex-tmp/dcat-blue-1215-service-qprod94b/evidence.tar.gz，SHA256 5258854305dfcd6126e19079be03e9ed838424228ce6c139971fd9b0558a5392。两次守卫分别按实占处理卡 2、5 各一个 ATK。后一次双入口完成 2/2，退出 0，容器和本窗隔离释放，卡 2、5 均 OK，复查无计算进程和设备句柄，/home 余 75 GiB。见[独立计算](qprod94b-w13-reference.json)和[清理后第三位差异](qprod94b-off.json)。续接单 API 双引擎实际专家归属与快照，保留各自 TP、DP、EP 顺序。不开 SDMA 诊断窗。

- qprod95 已结束。守卫 4072393，原件 .codex-tmp/dcat-blue-1215-service-qprod95/evidence.tar.gz，SHA256 9214a842ebe623aa4da82a8eeadb243be8cc0d72c62314ed5edc3b88a3474783。第 21 行显式 W13 尺度双入口 2/2，退出 0，服务及本窗隔离均释放，未停 ATK。复查卡 2、5 均 OK 且无本任务计算进程，/home 余 75 GiB。后续 PTQ 占用按开窗前实况再核。[末次读取复核](qprod95-review.json)和[专家分布](projection-inventory.md)已归档。按 §4.4 核 V4.1 对应专家的编码、尺度、消费和快照预算，保留超限拒绝。

- vprod96 已结束，守卫 164479，原件 .codex-tmp/dcat-blue-1215-service-vprod96/evidence.tar.gz，SHA256 acc24baee5fab9d2f9b7f577cc51c3f2ad5dc84bbdd4fccd088b10739463a19a。开窗仅停止实占卡 2 的 ATK f530f60314ea，未删除容器或数据。双秩 EP2 [只读对照](vprod96-review.json)完成 1/1，无写入。保留[退出警告](vprod96-shutdown.json)。守卫结束，服务容器和本窗隔离均已释放，卡 2/5 均 OK，复核无句柄、无计算进程，/home 余 75 GiB。后到卡 5 的 PTQ 映射按下窗实况处理。接 V4.1 W8 派生尺度和专家范围，保留 W4 预算和编码边界，不复开 SDMA。

- dev97 在 c5f396f3 完成 [W8 路由专家离线回放](v41-w8-reference97.json)、[构建](build-dev97.json)和[离库安装](cpu-dev97-installed.json)，无设备窗口。最近设备窗仍为 vprod96。下一步按 §4.4 核 V4.1 共享专家的临时操作数，区分动态量化生产、INT32 门控、去量化激活和下投影的真实读者，不把融合激活的输出当作可见的浮点生产源。

- vprod98 已结束，守卫 384440，停止经核实的卡 5 ATK 3cd842896c05，未删除。原件 .codex-tmp/dcat-blue-1215-service-vprod98/evidence.tar.gz，SHA256 774b4c0e02597bf9abd260dfb5f707ee6b593a59d9adcf4dea8b8bbb7ff6f88b。[首败](vprod98-review.json)保留，完成 0/12。双秩 clean 已审计，独立实例和隔离释放，卡 2/5 OK，无占用或计算进程，/home 余 75 GiB。后续核临时操作数的具体失败条件，不重开同版。

- vprod99 已收尾。dev99 提交 735a04c2，守卫 469587。仅停止经核实卡 2 的 ATK 5db6832997a6，无删除。原件 `.codex-tmp/dcat-blue-1215-service-vprod99/evidence.tar.gz`，SHA256 ea3253eb6d11ec46a365db0b6c0cc599826314508ea26d8e0cd129b8c194c5fa。退出码 0，隔离解除，双卡 OK，本任务无进程，/home 余 74 GiB。后续出现新 PTQ 映射，每次开窗重新查占用。见[实测范围](projection-inventory.md)及[路径核对](vprod99-paths.json)。下一步核 V4.1 W4 路由专家临时操作数和真实读者，按 §4.4 顺序。

- vprod100b 守卫 657543 已结束，原件 .codex-tmp/dcat-blue-1215-service-vprod100b/evidence.tar.gz SHA256 bf394cb919775f5aa226b1d5ee78ed2ae260ff2a25bf8dae643a19b89bf0beaa。仅停止实占卡 5 的 ATK 5caf1271c4be。第 9 行挂接报 inv 未定义，[两秩已回滚](vprod100b-review.json)，退出前两个正常请求完成。退场出现 EngineDeadError、强制回收和 4 个共享内存告警。专用容器已撤，卡 2/5 OK 无句柄和计算进程，/home 74 GiB。修复绑定依赖的来源后按影响范围复验。

- vprod101 已完成，守卫 754889。归档 .codex-tmp/dcat-blue-1215-service-vprod101/evidence.tar.gz SHA256 efeb38f39b66e8bb6be32ec33fa00d69f34a948b52584c4eae4546a891325fa6。卡 5 的 ATK 在开窗前退出，守卫未停容器。12 次同代恢复通过，[5 个变体双入口选中路径有改变](vprod101-review.json)，20 仅 W13 部分改变。60 个请求完成，关停告警见决策记录。守卫与服务已退出，双卡 OK 且无句柄，/home 74 GiB，后到 PTQ 留原状。接量化按变体与制品的范围对账及 Qwen4 双引擎路由，维持无自动接续。

- dev102 e4415d69 完成[显示勘误回放](vprod101-readers-replay.json)及[11 窗按范围对账](projection-coverage102.json)。80 次状态恢复，保留 21 次清理后同题 token 差异。无新增设备验证和资格。继续 Qwen4 双引擎按来源和专家归属处理临时操作数，先核真实分派及无效行，不用两个 B1 合成同批。

- qprod103 守卫 959383 已于 00:54:52 结束。归档 .codex-tmp/dcat-blue-1215-service-qprod103/evidence.tar.gz SHA256 8982b240e80f907eae6807c410ef2e329862897100b98c538f7394a1af8e0756。4 项完成，第 5 项查询错步，5 次状态恢复，见[复核](qprod103-review.json)。未停 ATK，容器已撤，卡 2/5 健康无占用，/home 74 GiB。下一制品 4656fc54 限同一显式选点，核原生双入口 7 项，保留单次读数不一致，自动接续关闭。

- 12 月 19 日 01:20:38 qprod105b 守卫 1155701 正常结束。原件 .codex-tmp/dcat-blue-1215-service-qprod105b/evidence.tar.gz SHA256 2ce46f16d5bcb28fc28950bb7b928d025649f319a982cd20524013c21d1b6664。14 次恢复及审计通过，[6/7 选中范围通过](qprod105b-review.json)。第 20 行第 1 秩没有相邻候选。[1 次补采](qprod105b-samples.json)对齐，无故障写重发。未停 ATK，容器已撤，退出前在途和未决均为 0。复查两卡 OK，无句柄，/home 74 GiB。dev106 在独立目录准备 V4.1 四层样板 V1、TP2/EP2 六个查询投影的混批验证。

- 12 月 19 日 01:33 两份无设备预检通过。[dev106](build-dev106.json) 先行，[dev107](build-dev107.json) 后续，封存输入、预检 SHA 见 queue-state 的 handoff.dev106、dev107。卡 5 暂由非 ATK 使用。未开窗，未自动入队。接续时先查卡 2/5、端口、守卫、剩余空间和归档，仍用原封装。

- vprod106 和 vprod107 的预检摘要已复查。qprod108 的只读预检亦已完成，限定第 20 行，前缀与物理槽证据见[定点依据](qprod105b-terminal.json)。卡 5 的非 ATK 占用保持，守卫未启动。接续以 queue-state.json 当前窗口和首次占用检查为准。

- 12 月 19 日 01:54 [vprod106 首错](vprod106-first-error.json)已核实释放，归档 SHA256 0eb0681af2d4d641287bd6df0ad2406aabf585c613d6e7621ae8448eb559102c。vprod106b 与原输入、wheel 及预检内容完全一致。vprod107、qprod108、vprod109 均有各自无设备预检，查 queue-state 的 handoff.dev106 至 dev109。复核双卡、进程、非 ATK 映射、端口和守卫后，优先手动核 vprod106b，禁止自动续窗。

- 12 月 19 日 02:08:27 vprod106c 守卫 1734885 已结束，14/14 清理通过，容器已撤，退出码 0。未停 ATK。原件 .codex-tmp/dcat-blue-1215-service-vprod106c/evidence.tar.gz SHA256 a28f7eaec5a66220f0090455219fe788de2d9092b1d64128e6b7643a52d143c8。保留 [106 首错](vprod106-first-error.json)和 [106b 资源冲突](vprod106b-preflight.json)。02:09:51 vprod107 守卫 1811551 接续，仅此一窗。实时状态以 queue-state 和远端 bounded.jsonl 为准。

- 12 月 19 日 vprod107 守卫 1811551 结束，14/14 恢复与审计已核，退出 0，容器已撤，无 ATK 停止，原件 SHA256 bb46ad4af15bcfbc12a610ae35b169af068fefd520c78d09bc78925dd18e9e5c。02:15:19 qprod108 守卫 1855278 接续，卡 2、5，时限一小时。接手先核 queue-state 和对应 bounded.jsonl。vprod109 已封存，不自动启动。dev111 只修复新 V2 工具入包，当前两个 A2 制品不变。

- 12 月 19 日 qprod108 归档 a5279805b2fb330a446b448e254c70b3a0d02609241843864ab7cd8a994c674f，基线 HTTP 400，未注入，已撤窗。vprod109 归档 fb38dc274bd9bd2cdda1f4c1e0c4f9c8bab67370ca1b37756197a8178ed81ae6，守卫 1950133 已结束，14 次清理和恢复已核，0 次 ATK 停止。02:37:08 qprod108b 守卫 2011841 手动接续，时限 3600 秒。vprod107d 独立预检完成，禁止并发开窗。逐窗先核 queue-state 和 bounded.jsonl。

- 12 月 19 日 02:59，qprod108b、vprod107d、vprod109d 分别在 02:48:22、02:53:24、02:58:25 结束。守卫 2011841、2103693、2145581 均已退出，退出码 0，各完成 2、4、2 次恢复与审计，实例已撤。三窗未停 ATK。124 卡 2、5 结束复核 OK、无任务，/home 余 73 GiB。无自动接续。下一步按 §4.4 核对双引擎上的全位置覆盖，现有回执只支持各自选择范围。
- qprod108b 归档 9ade6ec1188f7e8e7c0e94c3e27c7fcfc3d2ad4feb3ef3900e84ddbcd4f4989b，vprod107d 归档 a8793fc04d9f11d5c0ed76733f735da41128be23b8b9d75660e630cb85f543bc，vprod109d 归档 ac9ff2149e4acb433429370f64f7eeaeaffec8a353bf96a5e2329c18f4173bd1。各在 .codex-tmp/dcat-blue-1215-service-<窗口>/evidence.tar.gz，关联[局部范围索引](projection-coverage111.json)。

## 12-19 03:34 · qprod112 已释放

控制器 03:33:00 正常退出，14 项已复核，释放记录 completed=14、removed=true、exit=0。卡 2/5 健康且无占用，未停 ATK，/home 73 GiB。详见 [回执](qprod112-review.json)。继续 §4.4 路由专家逐层真实路径和跨引擎消费，先检查逐层证据的容量与清理，再按条件手动开窗。保留 qprod105b、qprod108b 的局部证据。

## 12-19 04:24 · qprod113 已归档，qprod115 在途

qprod113 04:13:39 守卫 2436402 结束。实例已撤，release 完成 12 项，卡 2/5 均 OK 无占用，未停 ATK，/home 73 GiB。原件 .codex-tmp/dcat-blue-1215-service-qprod113/evidence.tar.gz，SHA256 d0dc69333dd2058ff5a97b317563a89a33d863bc6ccf4e6b9c4c30fc8e65164a。第 13 次清理回复超限，保持失败，[首错](qprod113-first-error.json)和[前六对](qprod113-review.json)单列。不对旧实例重发请求。

04:17:50 手工开启 qprod115，守卫 2697492，单窗 3600 秒，卡 2/5，目录 /home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod115。只监看已封存 dev115 新实例，第 2 行显式 3、11、19、27、39 层和第 21 行十层 QSA 投影分别核双入口。后续以 [queue-state](queue-state.json) 为准，先核控制器与释放，禁止重复开窗。dev116 为共享尺度的定点补验预备，不自动接续。

## 12-19 04:31 · qprod115 已释放

04:30:21 守卫 2697492 结束。release 完成 4 项，退出码 0，实例已撤，无 ATK 停止。卡 2/5 OK 且无进程，/home 余 72 GiB。归档 .codex-tmp/dcat-blue-1215-service-qprod115/evidence.tar.gz，SHA256 7094bdb6f4b739179d4e0afb7435418b4ee44e24c436cc45440ec4dae636a501。见[双入口实测](qprod115-review.json)。下一项仅 qprod116，沿用 qprod113 的跨请求共享尺度取样，单 API 双引擎，不重复此前六对。

## 12-19 04:51 · qprod116 已释放，接续第 40 行

守卫 2807404 于 04:49:45 正常结束，未停止 ATK。双入口实测完成 2 项，实例已撤，退出 0。复查 124 卡 2、5 均 OK 且空闲，/home 余 72 GiB。原件 .codex-tmp/dcat-blue-1215-service-qprod116/evidence.tar.gz，SHA256 70e4ebea01d6ac32d86b33a8e78f27f1291c645d8cda5453de23cba4051dbf27。[逐帧核验](qprod116-review.json)和[范围汇总](projection-coverage116.json)已落盘。
下一项依次为 qprod117 完整 K/V 写址与 V4.1 联合 KV 对照。以 [queue-state.json](queue-state.json) 的活动窗、检查点和卡位为准，禁止自动接续或沿用旧单 K 结果。

## 12-19 05:22 · 第 40 行开发实测已归档

- qprod117 守卫 2954795 于 05:05:20 结束。归档 `.codex-tmp/dcat-blue-1215-service-qprod117/evidence.tar.gz`，SHA256 `89fad733a12baf595fdbbc563885ad25d2697fbc129572c4537999b47d7880bc`。两入口均恢复状态，同题清理后第 7、第 5 个 token 各自首次分叉。
- vprod117 守卫 3068574 于 05:12:03 结束。归档 `.codex-tmp/dcat-blue-1215-service-vprod117/evidence.tar.gz`，SHA256 `c4e0eb1b22d052280ee7bac150da386d82785be182fae9d91ec6975c852448c4`。退出时 Python 资源跟踪器报告 4 个共享内存对象待清理。容器使用 --rm、独立 8 GiB shm 设置，未配置宿主 IPC。未见逐对象回收证明。复查容器已撤。
- 两窗各完成 2 项，退出 0，守卫没有停止 ATK，释放后 2、5 卡均 OK 无计算进程，/home 均余 72 GiB。见 [双入口和因果判读](decisions.md)。
- qprod117c 于 05:14:28 开始，守卫 3109716，硬上限 3600 秒。只用原生服务，无扩展和注入。按 [queue-state.json](queue-state.json) 的实时记录监看，核 14 组同题同顺序的 8 token 对照。后续按 §4.4 继续检查模块归属与依赖。

## 12-19 05:40 · qprod117c 已释放，dev118 离库检查

- 无扩展对照 qprod117c 守卫 3109716 于 05:29:16 正常结束，退出 0，归档 `.codex-tmp/dcat-blue-1215-service-qprod117c/evidence.tar.gz`，SHA256 `7292e32b51025f6b4a0bb69ffece294a30d1c4b3bb009e3f28da6a6dbcd256f0`。没有停止其他任务。05:36 复核无活动守卫，卡 2、5 健康空闲，/home 余 72 GiB。
- 蓝区分支 codex/blue-v11-contracts-20261207，制品提交 383de4f14afcb8ffa50f15555bc1c051de365d1a。dev118 目录 `.codex-tmp/artifact-dev118/`，wheel SHA256 `76dec7e9d436edac783e6135443b6d5dcde82bd53b875590fde4e32e34f57d83`。安装代码 SHA256 `9cf8b1d3177c6b02aecdaa5f59f81c8e9a0a725011875bbbefa342b5f9e944f9`。构建和卸载回退已过，待四栈无设备安装、成员与接口复核。仅手工检查，禁止设备自动接续。

## 12-19 05:48 · 安装及四栈检查完成

- 末窗仍为 qprod117c，无活动设备窗。dev118 四栈安装及接口测试完成，未启动推理引擎。原件、首错、版本复算及对应环境见 [安装审查](release-dev118.md)。两份旧包已分别验证升级和回退。静态检查全部容器已退出，/home 余 72 GiB。
- 接续核对专用控制的成员顺序、全组回执、失败隔离和当前实际适用范围。先沿服务原路径复核，必要修正按实际影响测试。蓝区仅 2、5 卡手工窗，现场多卡未验，禁止自动续窗。

## 12-19 05:59 · dev119 有序成员复核及实权重回归

- 分支 `codex/blue-v11-contracts-20261207`，制品提交 `2550edff8390be2c45d1c7861f6ba33eb4cc2303`。目录 `.codex-tmp/artifact-dev119/`，wheel SHA256 `7f0c936151eda91a8ccc456dd207af4a14f1fb733335a172d015c519269d88bf`，安装实现 `5b0dc57a9d9aa0cbf7af9d4edeb6a17f3afc3b9eb682a2f2c5f4bc4cc3a5033c`。见 [构建](build-dev119.json)、[本地测试](cpu-dev119-final.json)、[离库安装](cpu-dev119-installed.json)。
- qprod119 为唯一活动窗，守卫 3389916，124 的 2/5，05:59:41 至最晚 06:59:41。目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod119`，输入清单 SHA256 `4ab499430daf8ccae4297966fc2c7622fc63a6cfa75fc709a3b09b6adad09a98`。在原生单 API、双引擎、DP2×TP1/EP2 下复核显式五层权重、十层尺度。沿用单窗及异常隔离规则。核 `bounded.jsonl`、`device/trial.log`、`device/state.json`、两入口原件与 `device/release.json`，回收由原守卫负责。状态不明时保持隔离，禁止重发、叠加守卫或自动续窗。

## 12-19 06:12 · qprod119 已收尾

- 北京时间 06:11:57 守卫退出，完成 4/4，退出码 0，实例已撤，卡 2/5 均 OK 且无计算占用，未停 ATK，/home 余 72 GiB。原件 `.codex-tmp/dcat-blue-1215-service-qprod119/evidence.tar.gz`，SHA256 `502f842865fd94b75adbc499a26715f08cb2dcaf62097b278f29b5226889a2aa`。见[逐项复核](qprod119-review.json)。
- 按 §4.4 及 §7 接续核查 show 对多目标的实际计数、query 的服务级完成量与逐成员计数。先回放原件，无需因展示重启实机。单 API 的 4/16 Worker [离库 CPU 对照](installed-paired119.json)不授予现场写入权限。双卡已释放，自动开窗关闭。

## 12-19 06:29 · dev121 离库复核

- 分支 `codex/blue-v11-contracts-20261207`，制品提交 `4c58d546af455487f6e32b03b02a48a85c97e440`，证据提交 `24f32349`。制品 `.codex-tmp/artifact-dev121/`，wheel `c94f126acc3f2373092e1e9ce67cb14a38d5f096b42fd04e9b1560c668ff6705`，安装实现 `b7404a7e65b3806ed538a21851b1280b9bc79044b3e55b6ce7f256f52763e856`。见[离库安装](cpu-dev121-installed.json)、[回放](display-replay121.json)、[当前两表索引](variant-trace-dev121.json)。
- [四栈无设备核对](image-review-dev121.json)已完成。124 与本地均在任务根目录 `dcat-dev121a-check` 下留有输入和日志。输入清单 `659a54aa577f6ad91520742d453b20a48529842f17339f12fd40f801e8f768d8`。四个临时容器已撤，/home 余 72 GiB，未占用设备。上次有卡窗口仍是已释放的 qprod119。未自动续窗。
- §4.4 接续检查单 API、双引擎实际控制与用户入口。核对可诊断、可试验和可正式使用的边界，按作用范围关联现有实测。必须另行核对现场的 DP2×TP2/EP4 与 DP2×TP8/EP16、.88 实际 0.34 及 1214。新窗须由本方逐个复核并手动管理。未冻结，未发包。

## 12-19 06:41 · qprod122 已启动

- `codex/blue-v11-contracts-20261207` 上 `192ed40bb688de0d825b0ccc8d9f10d48bf9fbc5` 构建 [.codex-tmp/artifact-dev122](build-dev122.json)，wheel `8a4213f63b03311455bf9377274beba2add75d6cdc204fb1d3131c3b052340e0`。124 目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod122`，封存 15 个输入，清单 `20b1ad4add83b1e1fbf2674919e57e9a815a1ed9f32004699c6861e9257746a4`。卡 2/5 开始时健康空闲，/home 余 72 GiB。手工单窗守卫 3639971，北京时间 06:40:54 至最迟 07:40:54。
- 重连先核 `bounded.jsonl`、`device/state.json`、`device/trial.log`、进程起点、原件和容器归属，仅监看本窗。等原守卫收尾后核 `device/release.json`、端口、卡位、撤销及主机空间，归档比对 SHA。状态不明保留隔离，禁止再开、重发写操作或操作他人绑定。
- Qwen4 真权重 DP2×TP1 EP2 单 API，保留 eager、异步与前缀缓存。第 2 行本次显式 7/15/23/31/35，与 qprod119 分列，第 21 行覆盖 10 层分离投影。核对逐入口成员、实际读者、新增 API 计数、快照恢复及空闲审计。

## 12-19 06:54 · qprod122 已释放

- `192ed40b` 安装制品，归档 `.codex-tmp/dcat-blue-1215-service-qprod122/evidence.tar.gz`，SHA256 `8c9fbb5c0bfded3a4ca1a959a766898ba29251bd4c1b4dcab7b9b546270f9d6e`。四个周期均成功，06:53:22 守卫 3639971 结束，容器移除。撤窗后两卡 OK、无进程或设备占用，未停 ATK，/home 余 72 GiB。无自动开窗。
- 先查[回执](qprod122-review.json)、[实际 CLI](discovery-live122.json)、[量化 24 窗](projection-coverage122.json)及[两表索引](variant-trace-dev122.json)。恢复和回答比较分列。两次权重选择相互独立，不可据此开全量。保留 qreload85 的首错，不再重跑 SDMA。
- 本地代码 `f21f806f`。离库四镜像核验在 `/home/dcat-q38-full-20261201/dcat-dev122a-check`，输入清单 `57a7638fb5502b2a190599ec36c588dc3dae02d89ad597a30db0954cce35163c`。重连先查各自离线日志与容器状态。下一项按 §4.4 复核其余量化变体的实际生产和消费范围、差异和未覆盖项。

## 12-19 06:56 · dev122 镜像复核

- 证据提交 `4a76b905` 后，[四镜像无设备复核](image-review-dev122.json)通过。124 目录 `dcat-dev122a-check` 和本地 `.codex-tmp/dcat-dev122a-check/review/` 日志一致，四个容器均退出，/home 余 72 GiB。无活动设备窗。
- 继续核对第 9、10、11、20、31、37 行每个具体选点的实际计算与证据差异。当前两表引用 [dev122 索引](variant-trace-dev122.json)，持久写入的判定单列。不因同一公开名称沿用其他选点的结论。

## 12-19 07:02 · 第 10 行原件复算

四镜像记录提交 `9d66879c`。已对照 qprod105b、qprod116 的两入口与最终查询，更正来源批次条件。后续核对 QSA、CV、共享与路由的实际生效范围。设备无活动窗。

## 12-19 07:13 · §4.4 已有双入口的逐项复核

无活动控制器，未续窗。已完成 [两模型按制品的 173 对历史判定](variant-trace-dev122b.json)。重放在原 dev122 wheel 上执行 contract_trace，保留 qprod117、vprod117 和原四组回执，参数为 `--coverage projection-coverage122.json --judgments projection-judgments122b.json --independent-reviews installed-reviews122.json`。与旧版独立留档。下一项查第 9、10 行扩展选点现有回执与可复用测量的差集，再核产品在默认范围的实际保护。不重跑第 2、21 行已验证的选点，不新增 reload 窗口。

## 12-19 07:26 · §4.4 独立量化测量 qprod123

保持原守卫 3905502，124 卡 2、5，07:24:35 启动，08:24:35 硬截止（北京时间）。路径 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod123`，先读 `bounded.jsonl`、`device/trial.log`、`device/state.json` 和各项原件。单 API，DP2×TP1/EP2，Qwen4 实权重。原守卫收尾后核 release、退出、端口、撤销隔离、卡健康及 SHA。未知时隔离，不重发。按 [queue-state.json](queue-state.json) 的 dev123 和 current_window 核控制器、制品、封存输入与镜像回执。之后再单独审核 V4.1 开窗条件。

源提交 `f79260cd012ab56f7e992d64aa79c3bb73984372`，见 [构建](build-dev123.json)、[离库安装](cpu-dev123-installed.json)、[含 CLI 的联合检查](cpu-dev123-union.json) 与 [CPU](cpu-dev123-final.json)。首轮打包检查拦住缺失的测量模块，已补入 wheel 清单，同一安装摘要的 293 项补充检查包含此前的 281 项。未改 qreload85 停点。

## 12-19 07:37 · qprod123 已释放

原守卫于 07:36:35 结束，0 次处理 ATK。设备脚本 3/3，exit 0，容器移除。再查卡 2、5 均 OK 且无计算进程，任务端口和控制器均空，/home 72 GiB。取回 `.codex-tmp/dcat-blue-1215-service-qprod123/evidence.tar.gz`，SHA256 `68388f42ff67cfcae604da128f66f6443ea5f4681c64a7f50076552d715c3e77`。设备与本地封存输入、check 及 device 清单逐项相符。[逐项回放](qprod123-review.json) 和 [按生产者抽样](qprod123-numeric.json) 复核通过。vprod123 已单独封存，见队列的 dev123 条目。无自动接续。

## 12-19 07:38 · vprod123

qprod123 证据已提交 `772e1286`。V4.1 同一 dev123 wheel，输入清单 `db48202fe33cd21fd1c7f5584de9b42f26ee9c7ec5b18090b20ce622f8b7410d`，预检 `c61398cd819f360903dca98a000376955eefdc18738826e3fa7efe3915b8d585`。124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod123`，守卫 4009991，卡 2、5，07:38:48 至最迟 08:38:48。启动前无本方旧守卫、端口及设备占用，72 GiB 可用。仅监看原窗 `bounded.jsonl`、`device/trial.log` 和回执，退出后看 release、设备、隔离及全清单校验。

0.32 A2 复用 vprod106c 的四层样板和容量 8 配置，TP2、EP2、前缀与异步均关闭。核六个主查询与索引读者，独立 dcat 测量不并入用户正式双入口或 .88 的 1214 现场结论。异常不重发。

## 12-19 07:43 · vprod123 已释放，待定点复核

07:42:34 守卫结束，未处理 ATK。脚本 3/3、退出 0、容器移除、无控制器和监听，卡 2、5 均 OK 无任务，/home 72 GiB。[两秩回放](vprod123-review.json)核对 960 次 QMM 读取及三次状态恢复。原件 `.codex-tmp/dcat-blue-1215-service-vprod123/evidence.tar.gz`，SHA256 `240eb4dce131c016c0d31e18396cbc0cac5bd1f03d882ed7ef3f630f97555137`。下一项仅定位 V4.1 样板第 10 行共享尺度的 7+7 个编码差异及停服预算。保留首次原件，不补跑无关项。确认新工具、新制品及资源后手工决定是否开窗，无自动队列。

## 12-19 07:51 · 单项诊断 vprod124

07:51:00 手工开窗，08:51:00 之前由原守卫 4086340 收尾。只读监看 124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod124` 下 bounded.jsonl、device/trial.log 和 device/state.json。无其他控制器，卡 2、5 健康、空闲，/home 72 GiB。状态不明隔离，禁止重复发起。仅第 10 行共享尺度独立 dcat 测量。以前一窗 vprod123 的原件作同形状对照，不将本轮作为原窗的重算结果。

提交 `100fb055a57367f7e085fb3e134ceeea96b16dd5` 的[构建](build-dev124.json)、[CPU 检查](cpu-dev124-final.json)和[离库安装](cpu-dev124-installed.json)可复查。封存输入 SHA256 `5894c5c66513b35f3db83f8750cf0eb0dec256eb252ad70454aae6c72e0b213c`，预检 `3da8255e798b35c713b7bee6dec6f1a62ee0778f175126b0039618512eb10265`。结束核停服前状态及审计、释放、进程与容器、原始清单和逐项 SHA，再审独立复算。

## 12-19 07:54:38 · vprod124 已释放

守卫 4086340 已结束，容器已移除，未停 ATK。卡 2、5 均 OK、无进程，/home 余 72 GiB。此时没有活动窗口或自动续窗。原件 `.codex-tmp/dcat-blue-1215-service-vprod124/evidence.tar.gz`，SHA256 `cf46107e0e8456b8e4d8146fd52cc208a795d68f71377af93b3942d9cad9de81`。复核[实收及恢复](vprod124-review.json)、[边界复算](vprod124-numeric.json)、[前后两次样本](vprod124-comparison.json)和[关停顺序](vprod124-exit.json)。对照见 [V4.1 台账](v41-41.md)和 [Qwen4 台账](q4-41.md)。

本次不再重测同一范围。继续 §4.4，从已安装制品与现有回执核对共享专家、路由专家及查询支路的量化覆盖差异，优先复用同源读者记录。涉及新执行路径才按影响做离库验证及手工窗。保留 qreload85 的限制及原始首错，不重启 SDMA 诊断。

## 12-19 08:07 · vprod125 共享专家门控独立测量

08:07:36 开窗，守卫 4186337，硬上限 09:07:36。控制器及原件目录为 124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod125`，只读检查 bounded.jsonl、device/trial.log 和 device/state.json。开窗前卡 2、5 空闲、健康，无活动 ATK 或上一控制器，/home 72 GiB。保持原守卫负责收尾，不并行开窗。异常按原规则隔离。

[代码 0c7b2d5e 的构建](build-dev125.json)、[CPU 测试](cpu-dev125-final.json)及[离库安装](cpu-dev125-installed.json)均已核验。输入清单 `ec9d54e57f92fc0d8766b0c82a4c6cc1106802d9ac9b5ac4fc75662bb0fd0e95`，预检 `1347e887d0bf4d35efbec5293b1f5288ab450a0ca43d67e4716b2b081a8eb67f`，V4.1 四层 A2 样板 TP2、EP2。仅 dcat 第 9 行及第 10 行两种语义，不覆盖路由专家、完整权重及黄区。下一项核对每秩编码、SwiGLU 实收尺度、下投影和归约后首个加法，检查状态恢复、关停先后和资源释放。

## 12-19 08:11:22 · vprod125 结束

守卫 4186337 已结束，耗时 226.36 秒，实例 3 项完成、退出 0，容器已移除。卡 2、5 均 OK 且无计算进程，无活动控制器、服务或残余监听，/home 72 GiB，未停 ATK。原件 `.codex-tmp/dcat-blue-1215-service-vprod125/evidence.tar.gz`，SHA256 `3058c5f6778ee8f1d08056ca04a2ac4040feccb3fe44087cb2eb2a3465752ecd`。已核输入、预检、设备文件全清单及逐文件 SHA。查[双秩](vprod125-review.json)、[门控数值](vprod125-numeric.json)、[制品差异](vprod125-impact.json)和[退出顺序](vprod125-exit.json)。

下一项按 §4.4 核第 9、10 行路由专家 W13 的数值证据，先复用 vprod109、qprod113 与 qprod116 的原始派发和消费记录。区分物理槽、同一来源的有效请求、远端专家与填充。保留融合 W2 证据缺口。无自动设备续窗。

## 12-19 08:24:40 · vprod126 手工开窗

`dev126` 对应 `d5695f783804e0fe90361d898bb2783b0429e7d7`，wheel `4392e4392343d1a7d45c0b61f514762b6961d5388069d46857638b743457d6d1`，安装实现 `2293a452b9876143b40234a57bddaa340efa20159ebe9d22bed17dd93dc99373`。输入清单 `405066faa31b83684ea53506b87d87031fbf2a7d362799eb12486bca6778b92a`，无设备预检 `a8fa8736986060881cbed098dc85b087024006ee785ae25176acb3c07ab0bd06`。[构建](build-dev126.json)、[CPU 回归](cpu-dev126-final.json)、[离库安装](cpu-dev126-installed.json)分别留档。V4.1 A2 TP2/EP2 四层样板的 W13 三项独立数值补证。单 API、原生 eager、容量 8、仅 dcat。窗口不增加 CFE 或黄区资格。

124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod126` 守卫 97399，2/5 健康空闲，/home 72 GiB。09:24:40 前由原 3600 秒守卫管理。接手先按 queue-state.json 查实际控制器、bounded.jsonl、device/state.json 和 release.json。状态不明隔离，不叠加开启。正常清理和收据完成后核退出、两卡、监听、全文件 SHA 和双秩消费，随后轮到 Qwen4 的同版独立测量。

## 12-19 08:28:22 · vprod126 结束

124 守卫 97399 管理 222.60 秒。容器移除、退出 0，卡 2、5 健康且空闲，无 ATK 停止、无服务或端口占用，/home 72 GiB。[原件复核](vprod126-review.json)与[数值](vprod126-numeric.json)已和 `.codex-tmp/dcat-blue-1215-service-vprod126/evidence.tar.gz`、输入、预检、逐文件 SHA 关联，归档 `c60b84ae5b64c35d3a8b45e5649a1a0e04e8c6e8c1d01eccdf2937e63e4cf9cb`。第 9、10 行三项独立测量均清理、恢复、空闲审计通过。退出日志仍有一处收尾异常，见[时序](vprod126-exit.json)。

下一项 qprod126，轮到真实 Qwen4 DP2×TP1/EP2。沿用同一 wheel，输入清单 `4df8a711d3bb386f43f9e5f38ea8fe551dcc45b01fb07dbc8e8068f27ad59229`。开窗前重核设备与所有权。旧 qprod113 的首次大回复失败保留，qprod116 的[长度回放](qprod116-w13-wire126.json)仅作风险检查。

## 12-19 08:30:56 · qprod126 手工开窗

`dev126` 代码 `d5695f78`、wheel `4392e4392343d1a7d45c0b61f514762b6961d5388069d46857638b743457d6d1`、安装实现 `2293a452b9876143b40234a57bddaa340efa20159ebe9d22bed17dd93dc99373` 与本轮 V4.1 一致。Qwen4 A2 W4A8 真实制品预检 `f3f47a12ee1e0eb344a7c738b9d9c9b92b9cf4fb70be8272dc3654d90c452fba`。单 API、DP2×TP1/EP2 两个引擎，eager、前缀缓存及异步调度不变。仅 dcat 测量路由专家的缩尺度、批内共享和逐行放大。历史双入口保持原适用范围。

124 目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod126`，守卫 142382，截止 09:30:56。双卡健康空闲，未发现需干预的占用。按 queue-state.json 先核实际进程和 bounded.jsonl，不能重复启动或释放其他窗口。结束后验收两侧请求、实际有序组、源行与专家槽、业务及空转、回传、清理、缓存、审计、释放和 SHA。后续按 §4.4 复核覆盖差异。

## 12-19 08:51 · qprod126 已释放并核验

守卫 142382 于 08:48:33 结束，3/3，退出 0。08:48:45 无活动控制器、业务端口或本窗容器，卡 2、5 均 OK 且无计算进程，/home 余 72 GiB。没有停止 ATK。原件 `.codex-tmp/dcat-blue-1215-service-qprod126/evidence.tar.gz`，SHA256 `e1b5c068b8786c290ab53733c3a65dec96daa01f8b74c9676330818b2b04ad0e`。远端与本地一致，输入、预检和实机文件清单已逐项比对，双侧状态恢复及审计通过。

见[复核](projection-inventory.md#qprod126)、[Qwen4](q4-trace-dev126.md)、[V4.1](v41-trace-dev126.md)。接续 §4.4 固定尺度下的证据缺口，先查第 11、37 行。第 9、10 行不重复入队。当前无设备窗，自动续窗保持关闭。

## 12-19 08:58:46 · qprod127 定点测量

手工窗守卫 330368，124 卡 2、5，截止 09:58:46，目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod127`。卡位健康、端口空闲，映射的其他容器为被动，无需处理。只监看现有控制器，依次核对 bounded.jsonl、device/state.json、release.json、exit-ack-0.json、文件清单和归档。禁止重复开窗和自动续窗。

代码 `fccbdb27`，[构建](build-dev127.json) SHA256 `e669a3007cccd4893794c1368416df17a6064418173f997771f41ba3b53b5449`，[安装](cpu-dev127-installed.json) `567b6f3b6f8f3436578e4ea6c2fc60de8ed3f00499e4c4034056c9ea389cc76b`，输入 `324dba60794ffae9da825cd4aad1867ede504210b68d84b83c5256fd09ffe493`，预检 `c3f6149ec8f5056b60b824ddbc8d1d4497822f93b7f84f7a163180d260b8304c`。维持原生 vllm serve、专用实例、单 API 双引擎、DP2×TP1/EP2、eager、前缀与异步，容量 8。独立 dcat 仅测第 11、37 行。保留 qprod112 旧双入口和 qprod126 第 9、10 行的证据。

## 12-19 09:10:28 · qprod127 已释放

守卫 330368 正常结束，两项独立 dcat 测量均已归档。卡 2、5 均 OK、无计算进程，业务端口和容器已释放，未停 ATK，/home 余 72 GiB。双侧实际消费、清理和审计见[原件复核](qprod127-review.json)。归档 `.codex-tmp/dcat-blue-1215-service-qprod127/evidence.tar.gz`，SHA256 `f2c937ee5fa56c84dd2d57e6ab3a6c1e117fdda6cf262119af46fed2e8cf503a`。

续接同轮 V4.1 四层样板查询投影，沿用 dev127，输入摘要 `5a5e7f8b6fb84574c75a089966555e1d152cced140af2a35ad46ef0aef9796b3`。先核预检和资源，自动续窗关闭。

## 12-19 09:19:08 · vprod127 独立测量

124 卡 2、5，守卫 466735，截止 10:19:08，目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod127`。预检 `dac550afe71f4361bf065d43a21c4a5250e27b682cc51e03b4e1165c6f21b3fa` 与 dev127 安装实现吻合。两次占用复查均为 OK、空闲，/home 余 72 GiB。0.32 A2 四层小样、TP2/EP2、单 API、容量 8，沿用该样板的同步及关闭前缀设置，关闭旧插件。

只监看本窗，核对 bounded.jsonl、device/state.json、trial.log、双秩实收、清理、退出回执与释放。独立 dcat 补 11、37 两项，原 vprod106c 双入口保持，资格未开放。

## 12-19 09:23:08 · vprod127 已释放

守卫 466735 退出，2/2，实例、端口已释放，无需停 ATK。09:23:21 双卡 OK 且空闲，/home 余 72 GiB。归档 `.codex-tmp/dcat-blue-1215-service-vprod127/evidence.tar.gz` SHA256 `7c98968f2b5bb324438784fa4758e4c1d2b83470713d4af6636f690e588ff744`，输入及设备文件清单一致。工作结果与[关停异常](vprod127-exit.json)分别登记。

后续仅补不同读者的第 11、37 行方向和裁剪样本。vprod127s 沿用 vprod107 的门投影，vprod127r 对应 vprod109 的 W13，qprod127r 对应 qprod113 的双引擎 W13。每个选择单独封存、手工核对后开窗，禁止自动接续。

## 12-19 09:25:34 · vprod127s · dev127

V4.1 A2 0.32 四层小样 TP2/EP2。独立 dcat 第 11、37 行，共享专家门投影，融合下投影未暴露独立量化生产源。 沿用 vprod107 的选择范围。124 卡 2、5，守卫 512719，截止 10:25:34。启动前两卡 OK、空闲，无其他活动控制器或本任务监听。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod127s` 下的 bounded.jsonl、device/trial.log 和逐阶段回执。状态不明保留隔离，禁止自动接续。

输入 `f2f921d6576846a5dc343aa154720ae83b1583e0886036df982dc235ea5eac56`，无设备预检 `7297b9e19fb356e6cf9413b9392b9c61075acca1b9798de147d9dad7d1838527`。同一 dev127 制品和离库安装摘要。独立 dcat 取样，不回填历史 CFE 或现场证据。

## 12-19 09:29:12 · vprod127s 已释放

守卫 512719 正常结束，2/2。卡 2、5 健康空闲，容器和端口已释放，未处理 ATK，/home 余 72 GiB。输入、预检、设备文件清单和归档已核对。原件 `.codex-tmp/dcat-blue-1215-service-vprod127s/evidence.tar.gz` SHA256 `26fec0b31fb6bc14671d5fb795dae1759b77920bed215243ab2230e9b9e7c5d2`。见[逐项复核](projection-inventory.md#vprod127s)与[关停记录](vprod127s-exit.json)。

## 12-19 09:31:58 · vprod127r · dev127

V4.1 A2 0.32 四层小样 TP2/EP2。独立 dcat 第 11、37 行，按真实 EP 派发的 W13，融合 W2 不外推。 沿用 vprod109 的选择范围。124 卡 2、5，守卫 557854，截止 10:31:58。启动前两卡 OK、空闲，无其他活动控制器或本任务监听。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod127r` 下的 bounded.jsonl、device/trial.log 和逐阶段回执。状态不明保留隔离，禁止自动接续。

输入 `92b68f4623b63b64fe8578bd1219ca5547ae9fbadc7e625b8736f660916e760c`，无设备预检 `195aeaa692b8564a49e44a88b5c1e9ebdd9c162dcc020f317d6ecb77b4c20c64`。同一 dev127 制品和离库安装摘要。独立 dcat 取样，不回填历史 CFE 或现场证据。

## 12-19 09:35:34 · vprod127r 已释放

守卫 557854 正常结束，2/2。卡 2、5 健康空闲，容器和端口已释放，未处理 ATK，/home 余 72 GiB。输入、预检、设备文件清单和归档已核对。原件 `.codex-tmp/dcat-blue-1215-service-vprod127r/evidence.tar.gz` SHA256 `622633a47d0f33270d601639fa5a3eaac48452d9431ef50758cff9f8f8bf040d`。见[逐项复核](projection-inventory.md#vprod127r)与[关停记录](vprod127r-exit.json)。

## 12-19 09:38:10 · qprod127r · dev127

Qwen4 A2 真实权重 DP2×TP1/EP2。独立 dcat 第 11、37 行，双引擎 40 层 W13，保留空载接收侧和源侧映射，融合 W2 不外推。 沿用 qprod113 的选择范围。124 卡 2、5，守卫 602031，截止 10:38:10。启动前两卡 OK、空闲，无其他活动控制器或本任务监听。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod127r` 下的 bounded.jsonl、device/trial.log 和逐阶段回执。状态不明保留隔离，禁止自动接续。

输入 `fa1385d909669ed8b1a14e2158858986791686b7750ca1419be70a85a7367c0f`，无设备预检 `136793f4846366337a9d62ed7881316db391633477ddb39087ae976be9007b13`。同一 dev127 制品和离库安装摘要。独立 dcat 取样，不回填历史 CFE 或现场证据。

## 12-19 09:53:14 · qprod127r 已释放

守卫 602031 正常结束，2/2。卡 2、5 健康空闲，容器和端口已释放，未处理 ATK，/home 余 71 GiB。输入、预检、设备文件清单和归档已核对。原件 `.codex-tmp/dcat-blue-1215-service-qprod127r/evidence.tar.gz` SHA256 `934ed1fd5c26990f1bef0aa2aec87243af096ed9412ac52eaec62c7f878a5901`。见[逐项复核](projection-inventory.md#qprod127r)。

## 12-19 09:57:20 · vprod128

V4.1 A2 0.32 四层样板 TP2/EP2 V1，容量 8。仅第 11 行共享门投影定尺度增益独立 dcat 算术回放。 124 卡 2、5，单 API，守卫 738011，截止 10:57:20。仅监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod128` 下的 bounded.jsonl、device/trial.log、逐步回执和释放记录，状态不明隔离。手工单窗，开窗前两卡均 OK、无占用、无其他设备窗。

输入 `75b0c1cfed2e705ecfbcc0ea626e4d4cbe7a0d60c8d7d1d226233a9580e79ed6`，制品 `3da64941135955b74721a76036eb7774667cdf6b1d39956e06074575c92a2c16`，无设备预检 `239f266c959c5d17f9a7ab9d2856f9055e0f8cd7e82605436c026a17a2f2f7ff`。 保留 vprod127s 第 11 行的差异，原始第 37 行无须重测。独立 dcat 诊断不回填 CFE。

## 12-19 10:01:05 · vprod128 已释放

守卫 738011 正常结束，1/1。卡 2、5 健康空闲，容器和端口已释放，未处理 ATK，/home 余 71 GiB。输入、预检、设备文件清单和归档已核对。原件 `.codex-tmp/dcat-blue-1215-service-vprod128/evidence.tar.gz` SHA256 `29574c943652b9f347b51be6d8c72a9de1741b3678e4cbb6ab0d60394c6bf38f`。见[逐项复核](projection-inventory.md#vprod128)与[关停记录](vprod128-exit.json)。

## 12-19 10:06:27 · qprod129

Qwen4 A2 真实权重 DP2×TP1/EP2 单 API，eager、前缀缓存和异步调度。仅补 W13 定尺度第 11、37 行各 4 处参考差异的坐标、分段和算术证据。 124 卡 2、5，单 API，守卫 797574，截止 11:06:27。仅监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod129` 下的 bounded.jsonl、device/trial.log、逐步回执和释放记录，状态不明隔离。手工单窗，开窗前两卡均 OK、无占用、无其他设备窗。

输入 `ded4cbf2e5975cd4c655d01fc2a8393d49870a46dc2a0aab29647f76159f9988`，制品 `2446b9b4d3885435aeedb214218c55cdb14a93c93a1b956b2c7b1c7ef89a4ac9`，无设备预检 `9420861b78716465066507830e39339dca512c5c1638ab6b40eca56f461311ea`。 [构建来源](build-dev129.json)、[离库检查](cpu-dev129-installed.json)、[CPU 清单](cpu-dev129-final.json)。只补 qprod127r 首轮 W13 跨秩差异的取证，不增加变体和资格。

## 12-19 10:21:14 · qprod129 已释放

守卫 797574 正常结束，2/2。卡 2、5 健康空闲，容器和端口已释放，未处理 ATK，/home 余 71 GiB。输入、预检、设备文件清单和归档已核对。原件 `.codex-tmp/dcat-blue-1215-service-qprod129/evidence.tar.gz` SHA256 `4883092aa61af24c83c1150313b8cd0748868c775f5f89a881342d9f09fccc76`。见[逐项复核](projection-inventory.md#qprod129)。

## 12-19 10:28 · dev129 四栈与两套旧环境

[安装与回退记录](decisions.md)及[四镜像](image-review-dev129.json)已核。124 的 `/home/dcat-q38-full-20261201/dcat-dev129a-check` 和本地 `.codex-tmp/dcat-dev129a-check` 保留 6 份日志。首两份 q2-offline.log、q2-offline-b.log 记录准备错误，成功的四份为 *-offline-c.log。输入清单 `8597a2d5c6f41b9f3adad73dd6d109a61a182b7509cff4f3bcb03895dc41339c`。临时容器均已释放，/home 余 71 GiB。按 §4.4 接续单 API、双引擎真实成员与审查链。dev129 的双卡控制通过不外推 4 或 16 Worker。当前没有设备窗。

## 12-19 10:56 · dev130 双引擎专用实例

[组与消费检查](decisions.md)采用新旧 CPU 回放与[四栈复核](image-review-dev130.json)。124 的 `/home/dcat-q38-full-20261201/dcat-dev130a-check` 与本地 `.codex-tmp/dcat-dev130a-check` 对应同一输入清单 873af85881b4ef6aa289dec5a5232668c06c754e7b8ff43bf444b288898d1c20。下一手工窗口 qprod130，输入 d461d07717ebc07ff98c0cfb766166fdbe0dd99943c56917c523eb8462bccb5e，限定 124 卡 2、5。沿用 qprod119 的实权重与第 2 行 3/11/19/27/39 层、第 21 行十层范围。检查顺序为预检、归属、守卫、设备、归档、双入口与释放。先查 queue-state.json 和远端 bounded.jsonl，禁止重复提交或自动排队。

## 12-19 10:58:34 · qprod130 运行中

守卫 PID 1112506，截止 11:58:34。124 目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod130`，卡 2、5，未安排自动接续。开窗前两次核验健康 OK、空闲、无打开设备句柄，无目标 ATK，仅一处符合既有被动映射。预检 `2e18f2c02263cb2e6585f81f5fa0264bf7753c9f5489fb1d9972a65ccc3d957a`。在此目录仅接续读取 bounded.jsonl、launch.log、device/state.json、device/trial.log 与操作回执。遇状态不明维持隔离并保留首错，核守卫终止与本任务释放后归档。

## 12-19 11:10:45 · qprod130 已释放

[窗口报告](qprod130-review.json)与[双引擎回放](qprod130-paired-replay130.json)均已核对。第 2、21 行共 4/4，20 轮 60 请求，2230 次实收，200 个快照区逐字节恢复。守卫 1112506 已退出，端口、容器与两卡句柄已释放，2、5 均 OK，未处理 ATK，/home 余 71 GiB。原件在 `.codex-tmp/dcat-blue-1215-service-qprod130/evidence.tar.gz`，SHA256 `4721e77d654ec6072eaac253ff75f86cbe85177870c43dfa6c4c5f01d8f1fa6b`。按 §4.4 继续多分片命令、读者和双引擎回放。无自动开窗，不重做此窗。

## 12-19 · qprod130 复核已入两表

多分片回放提交 `3260a20a`。当前[两表索引](variant-trace-dev130b.json)以 dev130 关联 175 对蓝区历史入口记录。保持无活动窗口、无自动接续。下一步核查 V4.1 的分片、索引与共享位置清单和双引擎恢复覆盖，明确参考栈与 .88 的差异。保留已核历史原件，不补开相同窗口。

## 12-19 11:33:32 · dev131 四镜像无设备检查结束

[安装和源码对照](image-review-dev131.json)对应提交 `f832f26c`，wheel SHA256 `d56bd118fc807b830f6c261ddc614188dcfeb6b4be407aba999649d8d1e0efa2`。124 目录 `/home/dcat-q38-full-20261201/dcat-dev131a-check`，同名本地目录在 `.codex-tmp`，4 份日志 SHA 对齐，均退出 0，容器已释放。未使用设备，/home 余 71 GiB。最近一次设备窗口仍为 qprod130。下一项复核 0.34 的 DP2 重放，已有 CPU 反例为同组错误摘要与布尔引擎号，现场尚未确认。在 `dcatpfi_tools/service_v41_replay.py` 续接本地变更，不重开窗口。

## 12-19 11:46:44 · dev132 四栈无设备检查完成

提交 `d9d02cbc`，[制品](build-dev132.json) SHA256 `423e35c988d1fa6a221ebe7e53cb3ae5c78b014936f471622c8ef2fabfd517c5`。124 和本地沿用各自的 `dcat-dev132a-check` 目录，分别在 `/home/dcat-q38-full-20261201/` 和 `.codex-tmp/` 下。[四份日志](image-review-dev132.json)核对一致，四个临时容器均释放，/home 余 71 GiB。本次只做离库验证和回放。最后设备窗口仍为 qprod130，未安排自动接续。

下一项处理 V4.1 备份容量只读报告。原 dev132 的同组总量核验会漏过派生对象数、存放域和别名矛盾。保留现场写入禁用和完整查询范围超预算的结论。继续核对逐字段、真实分片、不同 DP 副本与重放影响，保留 qreload85 结论。

## 12-19 11:57:13 · dev133 安装和受影响范围

提交 `e84e4fa0`、[wheel](build-dev133.json) SHA256 `69f782ccf0c25727dd4eef0e664a8dd24f27bee60ef494a8ebc6e8bda9f34509`。[四栈](image-review-dev133.json)输入 `8260bf735e803841030704371549125ae45b12973907e4f14ac281f640d78562`，124 目录 `/home/dcat-q38-full-20261201/dcat-dev133a-check`，均退出 0 且释放，/home 余 71 GiB。[旧回执和变体关联](variant-trace-dev133.json)截至 qprod130。第 2、21 行的下一组回归按 qprod133、qprod133t、vprod133、vprod133s 核实对应原配置。四份输入已分别封存，见队列 dev133.manual_inputs。每次只手工启动一个窗口，必须先核前窗和预检，不自动接续。qprod133 正在做实例专用无设备预检。

## 12-19 11:59:07 · qprod133 已开窗

Qwen4 A2 实权重，单 API 双引擎 DP2×TP1/EP2，保持异步与前缀开启。第 2 行显式选择 3、11、19、27、39 层，第 21 行十层分离 QSA。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1470565，期限 12-19 12:59:07，124 仅卡 2、5。输入 `09e088724d6f63eb01dabc9971e6fe7671b895b18fdd1cc114cdfc92cd1d8f9a`，预检 `63d77919d2fe3973f4acdf588fe9e86275c062f063f98bc3da391cf49d145832`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod133` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 12:11:24 · qprod133 已结束

qprod133 双入口 4/4，DP2×TP1/EP2 实权重。第 2 行显式五层和第 21 行十层分离 QSA 共 60 个请求、2250 次读取、200 份原址恢复。四周期同题 token 恢复与空闲审计通过。 [四周期核对](qprod133-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod133/evidence.tar.gz`，SHA256 `6de747593bfd7f54932ca0e9affd1733dc3d3d8297197c8b4d3886d10c8dd49c`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。下一项为 qprod133t 的 TP2 十层分离 QSA，先核对既有封存输入与首个模板实机参数。

## 12-19 12:13:55 · qprod133t 已开窗

Qwen4 A2 实权重，单 API、TP2，保持异步与前缀开启。第 2、21 行覆盖全部十层分离 QSA。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1578618，期限 12-19 13:13:55，124 仅卡 2、5。输入 `733e5726cb917006848ec8df61a35708a26f41cf78e66be39b46631833b4162d`，预检 `a187e3ee00df2cb09ee942055da455b1cfdb58331e1a4c2df5aa5b4aeee427d7`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod133t` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 12:25:54 · qprod133t 已结束

Qwen4 TP2 两入口 4/4，2 行每秩 20 个权重区，21 行每秩 40 个尺度区。两秩合计 3080 次消费，240 份原址恢复通过。第 21 行 dcat 清理后一次输出不一致，状态与输出分列，需同题核对。 [四周期核对](qprod133t-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod133t/evidence.tar.gz`，SHA256 `f3519ad8158ff977b04fe06016097ec974f664ff6ea58a0523e7ad0d0dd28d85`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。下一项 vprod133 的 V4.1 0.32 TP2/EP2 四层主查询及索引。

## 12-19 12:29:53 · vprod133 已开窗

V4.1 A2 四层 0.32 样板，单 API、TP2/EP2、V1。第 2、21 行主查询和索引投影。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1695089，期限 12-19 13:29:53，124 仅卡 2、5。输入 `f6053f4d268f54753e28560d3aa1d831a5a7edd253a093c24efa59af40ca02d5`，预检 `5c7aafcab0780ab107369aed66f33e78e81921c9f3114ee97594c4b0d98a5975`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod133` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 12:33:17 · vprod133 已结束

V4.1 A2 四层主查询和索引双入口 4/4，每秩 6 权重区或 12 尺度区，576 次读取和 72 份字节恢复通过。四对清理后 token 一致。退出确认第 331 行后框架强制结束进程并提示共享内存清理，不证明引擎优雅退出。 [四周期核对](vprod133-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod133/evidence.tar.gz`，SHA256 `60aef732e774bb24cb8df9797096f0dc562a7e3ac4881f85ade255f1dc2a1e43`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。下一项 vprod133s 独立复核 V4.1 共享专家量化线性。

## 12-19 12:36:32 · vprod133s 已开窗

V4.1 A2 四层 0.32 样板，单 API、TP2/EP2、V1。第 2、21 行独立共享专家的两组线性投影。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1740581，期限 12-19 13:36:32，124 仅卡 2、5。输入 `3c19c58ebf61ad7e6d69237f4280ae5f3f928ef6094f15be9790cd09eb5b33e8`，预检 `0235a1b5a3bc2645daa6f2b00360df5a0649ffc945af660070c69fe2d1f14825`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod133s` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 12:39:45 · vprod133s 已结束

V4.1 四层共享专家 4/4，每秩 8 个权重区或 16 个尺度区。两入口 768 次读取，96 份恢复通过。第 21 行两条入口均有 token 变化，清理后四项恢复对照一致。第 330 行确认后框架终止进程与资源跟踪告警另记。 [四周期核对](vprod133s-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod133s/evidence.tar.gz`，SHA256 `84c0b2959b6407c7f652a5b76eda674f594718e96691acc208aa7a36d3ff60c7`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。先核四个窗口的 8 份双入口结论及 dev134、135 的离库镜像结果，再按范围做持久改写与恢复解耦。

## 12-19 12:58 · dev136 离库检查完成

构建提交 `8c3a5b511`，wheel `fcbf07b033c95ae37257c24c36473b4f36ac8fdaea4b3066204dd7ba305cae6b`，安装身份 `bee8317281b87f552bbe5507b96a8b5dd0e8e847de355ec7b99b6d3895b8b3ed`。四镜像 [无设备回执](image-review-dev136.json) 摘要 `f9119e5c1fa3642bce6b898d44593677c50940dac949f004303c4b90b78122d5`。见[判据和范围](decisions.md)。首项 qprod136 单 API 双引擎，后续 Qwen4 单引擎、W13 两种分片及 V4.1 两处线性投影按影响逐窗核实。本地各输入在 `.codex-tmp/dcat-blue-1215-service-<窗名>/in`，原件同级，封存摘要归入 queue-state 的 handoff.dev136.manual_inputs。仅手工检查及接续，重启恢复未启用。

## 12-19 12:59:41 · qprod136 已开窗

Qwen4 A2 实权重，单 API 双引擎 DP2×TP1/EP2，保持异步与前缀开启。第 2 行显式选择 3、11、19、27、39 层，第 21 行十层分离 QSA。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1878371，期限 12-19 13:59:41，124 仅卡 2、5。输入 `6ef7a4fef70c9f6d8c715b9ac73540a96b8cf0fb3ae138feb8104e932ede35ee`，预检 `ffe454954796c6007fb32b6bc7c9cedf8e108101126fd427be7cc91c2027a67b`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 13:12:18 · qprod136 已结束

Qwen4 A2 双引擎 DP2×TP1/EP2 第 2、21 行双入口 4/4。5 层 INT8 加 96 两个入口实收 370、350 次，十层尺度及派生值实收 720、700 次。200 个写区逐字节恢复，四次 ON token 变化，清理后同题 4/4 相同。未覆盖 W4、融合第四片或黄区部署。 [逐周期核对](qprod136-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136/evidence.tar.gz`，SHA256 `1e3ddbb5dcc8927a09f25a2ebce7bc7e912ef563b7e738359f4a8f5b6757be06`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。接 qprod136t 单引擎 TP2，独立核实十层主投影及索引的原位写回和同题恢复。

## 12-19 13:15:05 · qprod136t 已开窗

Qwen4 A2 实权重，单 API、TP2，保持异步与前缀开启。第 2、21 行覆盖全部十层分离 QSA。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 1989354，期限 12-19 14:15:05，124 仅卡 2、5。输入 `3260ccbfa4a516d3d03f93285874bad13d72b0fdebcae7002c19507d08c607be`，预检 `43a3d4552333a3c385c5d3dfb938531684ccb1fb8662a5a4897265ba27f4722a`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136t` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 13:27:08 · qprod136t 已结束

Qwen4 A2 TP2 十层分离 QSA 主投影及索引，第 2 行两入口实际消费 800、760 次，第 21 行各 760 次。240 个物理区逐字节恢复，4/4 状态和审计通过，ON 均变化。OFF 3/4 同 token。第 21 行 dcat 第三 token 再见 24142→6105，qprod133t 同方向，qprod80b 无注入对照 14 对含 4 次同向、4 次反向。按 §5.2 保留跨窗专项，见 [逐题对照](qprod136t-off.json)，不判精确输出通过或残留。 [逐周期核对](qprod136t-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136t/evidence.tar.gz`，SHA256 `167893d9e8cc5bafab4eff45428cf5023b1d742852fbffb4c335884a471a82fd`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。接 qprod136w，独立核对 TP2 共享专家以外的首层路由专家 W13 尺度及跨秩数值恢复。

## 12-19 13:29:47 · qprod136w 已开窗

Qwen4 A2 单引擎 TP2 第 0 层路由专家 W13 gate、up 尺度局部快照。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 2098473，期限 12-19 14:29:47，124 仅卡 2、5。输入 `79a29a504aa2c1308c91c3f6a57b5235db9fa17dcc335462820fa2639a173878`，预检 `bc98f880461a8af51c6498e4951dd4880644831a128177ae76f53ceb86630be8`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136w` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 13:41:25 · qprod136w 已结束

Qwen4 A2 TP2 第 0 层 W13 尺度。两个入口各合并 512 个 gate、up 峰值域。dcat 20 步观测 212/256 个专家，CFE 19 步观测 209/256 个。分组算子和下投影两秩实收共 156 次。每秩每次 1 MiB 原址逐字节恢复，4 个写区和 2 次审计通过。ON 两次均变，OFF dcat token 相同，CFE 第三个 24142→6105，见[同条件请求复核](resident-controls-dev139.json)。 [逐周期核对](qprod136w-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136w/evidence.tar.gz`，SHA256 `9730082cb7245cfbb22ae74c5ac736a8c7b67a7439689aafdfe3ce3b2816a27e`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。接 qprod136e，按双引擎 DP2×TP1/EP2 逐侧核对实际 W13 路由专家、空载侧远端贡献和恢复。

## 12-19 13:43:59 · qprod136e 已开窗

Qwen4 A2 双引擎 DP2×TP1/EP2 第 0 层路由专家 W13 尺度局部快照。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 2203926，期限 12-19 14:43:59，124 仅卡 2、5。输入 `555884a87dc03d2e0df75c71fa0d6d6273855f8043fb10cc8470bcb15ef02968`，预检 `280b69416e80dbba3c088721e4a694e895cf5eccd4b22fcf6657a0c3b4995955`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136e` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 13:55:41 · qprod136e 已结束

Qwen4 A2 单 API 双引擎 DP2×TP1/EP2 第 0 层 W13。dcat、CFE 各 18 步，两秩分别识别 0–127 与 128–255 范围，实际触及 212、211 个专家。两入口分别 2820、3007 条跨引擎路由，其中 1323、2301 条由本地空载侧接收。144 次实际读取，非业务占位异常保留并单列。两次 ON 均变化，OFF 均恢复同 token。4 个写区各 1 MiB 逐字节恢复，全组审计通过，未授予 TP 归约或全层资格。 [逐周期核对](qprod136e-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod136e/evidence.tar.gz`，SHA256 `0c49021dea4adb5fa140e348c30b322697a04376a639613ccbc5cc591dfa1d30`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。接 vprod136，使用已封存 dev136，在 V4.1 A2 四层样板 TP2/EP2 核对第 2、21 行主查询及索引投影。随后 vprod136s 核共享支路。

## 12-19 13:58:07 · vprod136 已开窗

V4.1 A2 四层 0.32 样板，单 API、TP2/EP2、V1。第 2、21 行主查询和索引投影。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 2306109，期限 12-19 14:58:07，124 仅卡 2、5。输入 `e2ee2745a1daace45b48cbfae90e35eaff1b61f9dfd9736d7b8989bbd41e572f`，预检 `b607f4e66582d03f3305a9ae6b536845022d29e42a0bf7f2418c344c7fcd0ad6`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod136` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 14:01:26 · vprod136 已结束

V4.1 A2 0.32 四层样板 TP2/EP2。主查询和索引第 2、21 行两入口 4/4 状态恢复与审计通过，576 次 QMM 实收，72 个物理写区逐字节恢复。ON 和 OFF 四组均与基线同 token，不代表无内部偏差。退出确认前无错误，确认后 resource_tracker 提示 4 个共享内存对象待清理，见[时序](vprod136-shutdown.json)。保留警告，不判引擎优雅退出。 [逐周期核对](vprod136-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod136/evidence.tar.gz`，SHA256 `f52e5fb2401ab59ff1fdc264715e993aabbeb20407a8f4bd211eed171cb6189e`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。按已封输入接 vprod136s，第 2、21 行共享专家投影及恢复。然后进行 dev140 四栈预检。

## 12-19 14:04:24 · vprod136s 已开窗

V4.1 A2 四层 0.32 样板，单 API、TP2/EP2、V1。第 2、21 行独立共享专家的两组线性投影。核写前字段闭包、双入口、读者、逐字节恢复与审计。 守卫 PID 2348953，期限 12-19 15:04:24，124 仅卡 2、5。输入 `f79bae184ad37b8d3e375e9b7346519e0881543a40ed22776e5381be962e0c09`，预检 `dd28370b2f579e61af4f77fd9d18a5e1c60c5be0fcace92edcfb0e77a5ca996e`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod136s` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 14:07:37 · vprod136s 已结束

V4.1 A2 0.32 四层样板共享专家。4/4 状态恢复、审计和 OFF token 与基线一致。第 2 行两入口 ON token 相同，第 21 行两入口 ON 有变化。两秩共 768 次读取，96 个物理区逐字节恢复。退出确认后资源跟踪提示 4 个共享内存对象，见[时序](vprod136s-shutdown.json)，没有把容器移除当成优雅退出证明。 [逐周期核对](vprod136s-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-vprod136s/evidence.tar.gz`，SHA256 `0c75f0728fe304060a7d70ce2ee8c5f5a7f899ec528e74aaee5ce262850839f7`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。dev136 六窗收齐，核两模型完整表和变体差异。dev140 四栈离库无设备校验已开始，不重启。然后只读核对全部 W4 专家尺度。

## 12-19 14:13:36 · qscale140 已开窗

Qwen4 A2 单 API 双引擎 DP2×TP1/EP2，专用原生实例，不开启故障，不安装旧插件。只读检查第 21 行 W4 全层 W13 与 W2 尺度原值和拟改值。 守卫 PID 2409471，期限 12-19 15:13:36，124 仅卡 2、5。输入 `588de5f057788efc309ca26c35f351a005b561fb20d38218a2d749202ab93e96`，预检 `c394c10dce78dfbfa5f01f1f4e8c9fe13c0ffce379a24f53621e8d4c2e03f691`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qscale140` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和双入口回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 14:22:52 · qscale140 首错已保留

两侧完成冷装和缓存预热，单 API 在启动生命周期拒绝 READ_ONLY_EP_SCALE_SCOPE。无阶段数值回执，未证第 21 行全专家尺度。 [原始退出与首错](qscale140-first-error.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qscale140/evidence.tar.gz`，SHA256 `cc40d368a2fce3931677ce9f11f74f7172692758a70452a6a0a1e29559735105`。两侧 Worker 均有正常退出回执，业务未发送、无故障、无控制、无授权变化。守卫结束，容器已移除，2、5 健康空闲，/home 余 71 GiB。本次停 ATK 数 0。先核启动参数与真实前端客户端的差别，离线复现并定点修复，先复核后按既定守卫重试受影响项。

## 12-19 14:36:01 · qscale142 已开窗

Qwen4 A2 单 API 双引擎 DP2×TP1/EP2，专用原生实例，不开启故障，不安装旧插件。只读检查第 21 行 W4 全层 W13 与 W2 尺度原值和拟改值。 守卫 PID 2550648，期限 12-19 15:36:01，124 仅卡 2、5。输入 `6edccffc5081aae4f0a98dc3dfc351f830675337c1d145516d67dffbd6e0f403`，预检 `14f125b680f808d9dbdf41b280dfd0a83e35778d847c182695c49fd5a49a8826`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qscale142` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和两阶段尺度回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 14:47:16 · qscale142 已结束

Qwen4 W4A8 实权重、单 API、DP2×TP1/EP2，5 波共 10 个请求，各侧 5 个。40 层共 30,720 个逻辑投影，W13 与 W2 每秩 80 个尺度对象共 120 MiB，工作负载前后各自原值和拟改值一致。零写入，未判故障消费或恢复。初审遗漏单前端日志，离库按实测 PID 和预算核实单端停止、双侧排空、PLE 释放、两秩正常退出，初审原件保留。 [双阶段只读核对](cold-qscale142-replay.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qscale142/evidence.tar.gz`，SHA256 `b7a49e8d55b52b5e6e25bd3a1972a9c6af3a8e948c56e94dad13ec063a80b931`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。按 §4.4 接续 2、21 的全组数值写入与恢复分离，先完成独立制品验证，限定适用范围。大范围未获实际重启授权，禁止实机无备份写入，继续有明确回滚路径的工作。

## 2026-12-19T14:53:16+08:00 · 第 21 行独立原语

dev143 `fa44579fa9d67ad09ab7de3c2c1f49efc930f6ca`，wheel `37216496041689102017f37d3ecb593789389ed516bdb6874f65a4e3cde253ee`。完整 CPU 1506，另有两个 POSIX 用例跳过，独立安装 11 + 404，dev142 和两份旧包升级回退通过。工具补查 qscale142 初审遗漏的单 API 记录，详见 [决策](decisions.md) 和 [离库复核](cold-qscale142-replay.json)。当前无活动窗口，无自动续接。继续第 2 行 W4 全层码偏移的预检，先核实打包、字节、计数、工作区与实际分片。两模型无大范围写入或重启许可，不使用 SDMA 重试。

## 12-19 15:11:07 · qcode144 已开窗

Qwen4 A2 实权重，单 API，DP2×TP1/EP2 原生独立实例。零写入，未启用插件。只读检查第 2 行 W4 全层 W13 与 W2 的原始码与有符号偏移拟改值。 守卫 PID 2766724，期限 12-19 16:11:07，124 仅卡 2、5。输入 `9f8d753aecf660c0ef12329aa0a1cdd1e9db7b5e60efad8ab5b84528dca4526f`，预检 `6686f54d8e19424b3a762b79acd38993d18c52b0a92ebbac5ec79b84cdf3767c`。只监看 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qcode144` 的 bounded.jsonl、launch.log、device/state.json、device/trial.log 和两阶段码值回执。先核控制器与代际，禁止重复启动，未知状态按原规则隔离。

## 12-19 15:23:18 · qcode144 已结束

Qwen4 A2 单 API 双引擎 DP2×TP1/EP2 实权重。第 2 行只读核对 40 层 W4 路由专家 30,720 个逻辑投影、每秩 80 个物理对象和 7.5 GiB 码字。按独立 INT4 加 6 饱和，预计 31,996,666,405 / 32,212,254,720 个码变化。五轮共 10 个请求，两侧各完成 5 个。20 组启动承诺与业务后全量回读匹配，实际零写入，未证明故障消费或恢复。 [第 2 行码值只读核对](cold-qcode144.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qcode144/evidence.tar.gz`，SHA256 `d869714481a3471d58c94624e37d7c53c0da24a68fe20c8406b4b56d65f09dcd`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。核第 2、21 行物理范围、恢复方式和写前全组回执，按可验证的恢复路径继续实际消费者接线和定向验证。保持既有快照上限，未经授权不得重启或无备份试写。

## 12-19 · dev146 离库复核

dev146 使用 142 与 144 两个归档复核真实物理范围，四次离库 CLI 回放均识别单对象和整秩限额。 [实际回放结果](ep-recovery-dev146.json)及 [离库检查](cpu-dev146-installed.json)。第 2 行 Qwen4 打包 INT4 与 W8 码值分开，第 21 行尺度与派生字段去重。上个实机窗口为 qcode144，守卫与实例均已结束。继续第 2、21 行的实际算子读者和分支接线，核对准备、实际读回、消费和恢复的边界。不重跑原只读窗。

## 12-19 · dev147 专家读者与跨引擎派发

提交 `2f266ec2291c6d7ce73d0199c2f8c9eae410f76b`，wheel `f61d73bd0299a5fb52ae6f7c454a507d55afd997c740ec1bf5763cb0dcae68e3`。CPU 1522 项通过，两个目标系统用例跳过。离库安装 11 + 419，验证上版和两个旧包升级与回退。见[读者范围重放](ep-readers-dev147.json)。本次未开窗。qcode144 为最后关闭窗口，禁止自动续接。

下一项核对第 2、21 行未完成写入、停用回执和旧代隔离，绑定双引擎及所有 Worker。保留独立恢复权限，未获授权不执行无备份试写或重启。W4 双读者与有效派发只完成 CPU 关联，缺真实全位置变更、后继消费、释放和恢复证据。未对黄区 0.34 栈作通过判定。

## 12-19 16:08 · dev148 终态隔离和四栈

`02b131efb52037eba87d93b607db2c686675054d`，wheel `1604d52c78d538b68d1abddb741d2ebcd217967a99a04b0c771cd9411f5afcf2`。CPU 1527 项，两个 Linux 专项分别在四份参考镜像通过。离库 11 + 424，升级回退通过。三份[双入口归档回放](ep-hold-dev148.json)共 20 次切换，100 个阶段，200 份 Worker 回执。当前终态保护与异侧异常汇总通过 CPU 测试。未用真实无备份实例写入或重启。

124 上 qcode144 已收尾，16:00 两卡正常空闲。无设备目录 /home/dcat-q38-full-20261201/dcat-dev148a-check，四次 c 日志已归档，临时容器退出，/home 余 71 GiB。下一步按 §4.4 先核服务 TP 与专家内部 TP，接有序 EP4/16、有效派发和返回消费，分开 .88 的真实 0.34 和旧参考。未新增设备排队。

## 12-19 16:29 · dev149 专家槽与双引擎行映射

提交 `f172b5c4c966a09fce5fb48b8e39ffcd9e1d7e08`，wheel `efa8241e0e03c91290af37edc896c2361a2dfde3d9d42e9e566ba4025cbc2d96`。两次干净构建一致。CPU 1529 项通过，两个 Linux 专项待本版目标镜像。离库 11+426，dev148 和两套旧包升级回退通过。[双表](variant-trace-dev149.json)及[按制品的比较](receipt-impact-dev149.json)复核旧 47 版 193 项，保留 112 项专项差异分析。资格不变。

产品只读登记已区分服务 TP、专家内部 TP、DP 列、SP 和 EP 顺序。逐步汇总通过 CPU 4/16 秩实参及合成交换记录，覆盖空载接远端、掩码空洞、两次逆排、旧代、漏秩、饱和及别名。融合只见实参和总数保留未证。未在 EP4/16 采到真实派发或做持久写入。未更改 EP2 的正式开放范围。

124 末窗仍为 qcode144，未排新设备窗。下一步用固定提交的 49 份上游源码做 0.34 静态差异检查。保留 0.32 旧清单、公开 1214 与 .88 修改栈三种来源，核实 V2、真实加载及恢复。未经现场确认不签发 .88 许可。

## 12-19 · dev150 四镜像收尾与 Qwen4 交付优先

提交 `cd64df26f7ab60ab56326b06a921a3c55094c091`，wheel `3dc086e765f593d6ca3748edc2c0103b0fd89872880540517b7a957bdc3b12d0`，重复构建一致。CPU 1533 项，离库 11+430，升级回退通过。[四镜像](image-review-dev150.json)每套均有 67 项导入、12 类检查和两个 Linux 专项。124 上 dcat-dev150a-check 的 4 次无设备检查已结束，输入和逐份日志按 SHA 复核。末个设备窗仍为 qcode144，不自动开窗。

[两种元数据与镜像](v41-comparison-dev150.json)均命中参考 0.32 的 8 个控制文件和 13 个专家文件。与[固定的上游 0.34](v41-upstream-dev150.json)对照，控制文件 8 个不同，专家文件 11 个不同。两套元数据共用 config.json，实际量化清单可以区分。[原接口离线对照](v41-034-methods-dev150.json)覆盖分派、全员回包和 direct 重载限制。未加载 .88 修改版，不签发现场许可。

**续接**　依 PLAN 第 1、2.3、4.4、5.2、7.3 节，本周优先 Qwen4 的 .84 8181 对应专用实例。单 API、双引擎、DP2×TP2/EP4，保留业务 Middleware 和前缀缓存，专用实例 eager、MTP 关闭。两模型独立报批。V4.1 完整工程排下周。先核原语、语义位置、部署绑定与执行函数，量化八行优先。将 [qdpc54 取证回放](ep-exchange-qdpc54-dev150.json)与 dev149 的实际槽核对衔接，按真实派发取 W13/W2 和回程。保持原件的严格检查首错。全位置需重启的策略不等于获得重启授权。

## 12-19 · dev151 原语拆分与构建门禁

`c313d39455e4e1cbf4ded0bf7e6fbcdf841f4d12`，wheel `1a065c33cdff5071ba00002f81a4c8f9af516c8b6c7604e3118eb661bc1bca3d`。CPU 1539 通过，两个 Linux 测试待本版另核。离库 11+434、升级、回退通过。两次干净构建相同。[构建检查](mechanisms-dev151.json)与[安装源码索引](variant-trace-dev151.json)逐变体比对。两表各 41 行，30 行有 35 个目录变体，含量化 8 行 9 变体。W4 码偏移为独立试验定义。未据此开放或认定恢复。四镜像实装记录仍属 dev150。

按 §4.4 先接 Qwen4 双引擎真实专家读者。下一步核实有序 DP 列、双侧调度、同一生产事件的 W13/W2 取参、反排列和本地裁剪后的读者。非 SP AllGather 的 DP 归约可能只返回 TP 局部值，核另一路 TP 及共享专家合并。保留 qcode144 末窗，无自动续窗。

## 12-19 · dev152 四 Worker 专家取证

提交 `3bcb11846dae448ef227b534f72900e0453875e5`，wheel `6a2f12c0f2c46d703215f497c0047601c24d4ef84b71f132ca6c9e1a4189985c`。[构建](build-dev152.json)、[CPU](cpu-dev152-final.json)、[离库](cpu-dev152-installed.json)、[安装版索引](variant-trace-dev152.json)、[两次构建及 165 个函数的关联](mechanisms-dev152.json)。1541 项通过，2 项由 Linux 目标另核。离库 11+436 通过，dev151 与旧包升级和回退已核。首建漏打包被拦截，补 setup.py 后重建。用同提交的干净源码比对，避免工作树的后续入口改动污染审查。47 份历史制品、193 项对照保留证据边界。

四 Worker 仅 CPU 构造，V2 槽位、占位 NaN、远端真专家、写入槽、两列 DP 归约、共享分支和 TP 双成员相加均有正负例。该观察适配器仍须按目标栈接入运行回调，未在 .84 上启动。下一步核 8181 对应专用实例的原中间件、容量 32 和双入口四成员回执，随后继续专家全域与量化全位置。末窗 qcode144 已结束，17:10:54 只读检查 124 两卡 OK，/home 71 GiB，无新增设备窗。

## 12-19 · dev153 专用控制和 .84 参考配置

提交 `7a00c2d43035acce2c2b0e7b7f46050f8d307276`，wheel `af910a8e56cf46ebdfdcd5dfd12918b5e07d1ef44161ad2643b085db26bbc2fb`。见[构建](build-dev153.json)、[CPU](cpu-dev153-final.json)、[离库检查](cpu-dev153-installed.json)、[安装执行索引](variant-trace-dev153.json)、[差异](receipt-impact-dev153.json)、[A2/A3 预检原件索引](image-review-dev153.json)。1551 项 CPU 通过，离库 11+436。升级回退通过。两镜像各自核验 68 个导入、12 入口类、8 个调度源码、2 个 Linux 用例和 10 个中间件用例。独立目录 `/home/dcat-q38-full-20261201/dcat-dev153a-check`，入件清单 `a88273792787beff20c2f0cbbc884b20ffe88eee6b6dc41026d64d7d2891b577`。Q2、Q3 的临时容器已退出，无端口或设备，末次 NPU 窗仍为 qcode144。旧包未改。

CLI 按顺序追加 `--middleware anomaly_middleware.AnomalyMiddleware --middleware dcatpfi_tools.service_dedicated.Middleware`。两镜像的原生注册、FastAPI 实际栈、一次授权流、关流拒绝、流式租约和计数通过。测试使用同名合成类与替代启动边界，未启动真实引擎，未调用现场类。容量 32、最大模型长度 1048576、批 token 4096。异步 CLI 无显式设置，实效待核。下一项接续双入口四 Worker 审查，保留 EP4 各段及 W4 消费缺证。

### dev153 四成员验收与 124 回归准备

[配对核验](paired-review-dev153.json)将每入口的签名、具名变体及实际层范围交给已有投影验收器。校验四 Worker 的实收、真实读者、快照恢复、缓存与空闲。源码 22 项和离库 19 项通过，包含 dcat 与 CFE 记录串用及错代拒绝。离库为 CPU 夹具，只覆盖所列组合，未执行 .84 现场命令。验收后处理变化不影响已测 ASGI 启动和产品 wheel。

124 的上次守卫 qcode144 已结束。qprod153 复用 qprod136 的单 API、DP2×TP1/EP2 配置，针对已变更的入口及计算补验。封存输入 `4cae863aefc7c6c0a2bd9cf29e5e2954cbd5c73e787b6b5b345560aafe7ef249`。第 2 行显式五层，第 21 行十层分离投影。仅局部快照，不做整服重启。

### dev153 逐读者汇总修正

`projection_coverage.replica_readers` 与四卡 `paired_q4.cycle` 采用同一份逐步检查。先核全部 Worker、同代组成员与实际容量，再核 TP 组内请求及有效行，跨 DP 仅按引擎判重复。各物理读者单独计数。旧两卡档案仍限每侧一名。四卡缺成员表、重复、旧代、错行、跨组重复与越界均拒绝。[离库 36 项](paired-readers-dev153.json)与[七个历史双引擎窗口 38 周期](reader-replay-dev153.json)已核。此改动仅在回执审查工具，未替换运行中 wheel 或脚本。qprod153 原守卫开始于 17:30:25，截止 18:30:25，启停以队列和原件为准。

### 第 10 行共享尺度的命中波次

[逐入口复核](shared-waves-dev153.json)从历史投影清单读取原件 SHA，逐次核累积计数与增量，限定同一启用代际。Qwen4 的 qprod75 两入口首次命中在第 4 波，qprod79、qprod105b、qprod112、qprod116 的 8 个周期在第 3 波。10 次首波均未命中，首次消费波次都缺同题 B/D。保留原读证、恢复与原先首波差异，未匹配效果置空。上述波次使用从 1 起的显示序号，原件波次下标从 0 起。

[新增采集与核对](shared-controls-dev153.json)仅在后续适用的 Qwen4 共享尺度验收中采集多请求波次 B/D，以输入摘要、题号、choice、真实 token 和该波 query 增量复核。匹配仍不代表每个请求都有写入，A 组同配置无扩展对照与现场业务中间件另证。实验驱动手工开窗，未改 qprod153 远端的任何文件。

## 12-19 17:42:43 · qprod153 已结束

dev153 A2 DP2×TP1/EP2，容量 8，前缀和异步开启。第 2 行五层选区和第 21 行十层分离投影各 dcat、CFE 通过。每周期五波 15 请求，计 2260 次物理读、200 个写入对象回读恢复，四次首题 ON 改变、OFF 与基线一致。见[作用域及回执](qprod153-coverage.json)。只签局部快照开发证据，INT8 码偏移单列，不外推 EP4、完整范围、A3 或黄区 ELF。 [逐周期核对](qprod153-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod153/evidence.tar.gz`，SHA256 `6691ad7064705377c6004bfca0722a77c763d0193410438ec92e3beec757520f`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。按 §4.4 继续专家来源与调度适配。先核实 32 槽来源和同列双引擎，再接全组第 7、13 行及 W4 写后实收，留存未授权重启边界。

## 12-19 17:53 · dev154 离库完成

提交 be5c80f5，wheel SHA256 86116dd74eb85bcd418aa1cc6abbf59649c5072e5eacb828120740804e3458da。双构建、[离库安装](cpu-dev154-installed.json)、dev153 和两款旧包升级回退已核。按 [Qwen4](q4-trace-dev154.md) 和 [V4.1](v41-trace-dev154.md) 各 41 行保留版本和证据范围。[差异表](receipt-impact-dev154.json) 关联 48 份旧制品、195 组对照。qprod153 新增两个局部判读，投影原件累计 120 周期，24 个首波恢复回答有差异。

下一项 qprod154 为单 API DP2×TP1/EP2 的 Qwen4 路由专家，沿用 qprod116 启动参数。只补第 10 行共享尺度的同题多波对照及来源帧变更，不重复已核的局部持久权重。执行前重查原件、输入、无设备预检、守卫及卡 2/5。单次 3600 秒上限，严禁自动接续。

## 12-19 18:12:32 · qprod154 已结束

dev154 在 Qwen4 A2 单 API DP2×TP1/EP2 专用实例完成第 10 行共享尺度 dcat 和蓝区 CFE。双入口都在第 3 波首次真实改变 W13 同槽编码和尺度，分别第 31 步、第 18 步。首个合格波同题各四条，开启时分别 3 条、1 条 token 序列有差异，恢复后 8/8 与同代基线相同。每入口均 40 层 W13 有改动，W2 融合生产未暴露，作用域保持部分机理一致。未逐题证明消费，未授予现场资格。[逐波复核](qprod154-coverage.json)。 [逐周期核对](qprod154-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod154/evidence.tar.gz`，SHA256 `418de482b732ffd597c6d949b4c271eadb1313adc25e45e138a15a58395cf253`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 71 GiB。本次停 ATK 数 0，没有重启服务或授予资格。按 §4.4 在 dev155 核四 Worker 专家汇总和恢复边界，继续核实际专家并行宽度、7/13 路由分派、2/21 持久范围。无自动开窗。

## dev155 四 Worker 汇总与第 10 行测量复核

无在途窗口，最后实机回执仍为 qprod154。dev155 源提交 5bb4e0c6，wheel SHA256 `0248c3714dfc39b3b95c45d3ef072ae71c625f5a2cbebe90e96dd06e93ce8537`。两次干净构建相同，CPU 1568 项通过，离库安装 11 项入口与 484 项补充检查，升级回退沿用两套旧包和 dev154。四 Worker 汇总核对列、来源、成员和实际容量，未在 .84 上执行。

[Qwen4](q4-trace-dev155.md)和[V4.1](v41-trace-dev155.md)均保留 41 行。[历史对照](receipt-impact-dev155.json)覆盖 49 份历史 wheel、196 对回执。保留 qprod126 第二代对 qprod116 的原始关联，不将独立测量重配给 qprod154。第 10 行实际共同编码在第 3 波出现，W2 融合生产仍缺证。下一步按 §4.4 分开服务 TP 和专家 TP，核实际专家布局、消费与回程，保留写入门禁。

## §4.4 续接

d3f81844 已封存 dev155 汇总与 qprod154 回执。下一步先解服务 TP2、专家 TP1 的 W4 实物绑定与双列回传，再核全域第 7/13 行、分支可达性、调度矩阵、同名变体和四卡正式验收链。按版本复用历史原件，未启用自动续窗，未获 .84 操作或正式发布授权。

## dev156 W4 专家列

提交 16d30a0a，wheel SHA256 `0f1b61225918d0cc3ba05ff6c9097c83415411180c3023814f09d6e56f964566`。CPU 1570 通过、2 项限平台。[离库](cpu-dev156-installed.json) 11+485 项，含非连续四 Worker 的实际绑定代码、W4 码和尺度、远端空载侧及终止回执。V2 模型与设备为 CPU 替身。两份 [Qwen4](q4-trace-dev156.md) 与 [V4.1](v41-trace-dev156.md) 台账不增加设备通过数。末窗和卡位释放证据仍为 qprod154。下一步核共享专家启用 DP 时的先归约、后合并，独立于已核的后归约路径。

## dev157 · 复制共享专家与 TP 归约先后

代码 fe62ad1d，安装包 SHA256 0529b1e92bfc95d9979c1a18aff789c72ca696b089b1e799b7fd1f0d703eaaaf。两次离库构建一致。源码通过 1570 项，另两项需目标系统。离库主检 11 项、补充 485 项及两旧包升级回退通过。见 build-dev157.json、cpu-dev157-installed.json、mechanisms-dev157.json、receipt-impact-dev157.json。

.84 复核重点为 EP 与共享专家复制且非 SP 的路径。补先采集路由结果的归约前像、归约后实参、共享分片的汇集及去补齐、最终相加和回程，保留晚归约分支。原址覆盖和尾部填充的 CPU 对照可区分乱序和错列。未接入现场真实四卡调用，不从构造结果签发写入资格。末窗仍为 qprod154，已释放。无自动续窗。下一项核机理属性与具名版本，再接分派取证。

## dev158 · 目录与具名机理

代码 203301e3。wheel SHA256 `cc06b4ccf692a4db69576090a3c830b8d85eacaeee8c02dc6442180af5b90fb0`。完整源码回归 1573 通过，2 项需目标平台。离库 11+487 项及升级、两历史包回退通过。第一次回归 test_projection_contract22 发现未绑定时缺默认 gain，已保留默认参数、标明仅限目录并另列实例分支。

[构建核对](mechanisms-dev158.json)和[安装后核对](variant-trace-dev158.json)逐条对齐两模型各 41 行、35 个名称、量化 9 变体。16 类仅作分析属性。采样名称兼容，计数器复用和指数噪声的版本、函数与读者分别留证。另见 [Qwen4](q4-trace-dev158.md)、[V4.1](v41-trace-dev158.md) 和 [历史影响范围](receipt-impact-dev158.json)。未将旧回执缺失的原语编号用本版倒填。无新设备操作或资格，末窗仍为 qprod154。

## dev158 · 参考通信与调度边界

[参考分派与调度](q4-dispatch-dev158.md)和[安装版回放](q4-dispatch-dev158.json)已复核。70 项参考函数路径、17 组 CPU 调度及 16 项相关单测通过。未复开 qprod154，无设备资格变化。后续先处理第 7 行有效派发与占位，再接第 13 行全组准备与读者。

## dev159 · 有效路由、逻辑选择和实际合并参数

代码 3a35ce74，打包修正 c29fba6a，wheel SHA256 `58c3b3e94c3fd78230a2c5a75371e6f969ac30ffe13ff3fc103b288d70914c23`。源码 1581 通过，2 项需目标平台。首次构建 ARCHIVE_UNIQUE 检出了漏装 service_ep_route，补 setup.py 后重建两份一致。离库首轮测试夹具缺 q4_dispatch_review，补到测试目录后 11+495 通过。两历史安装回退和上版升级回退通过。参考[安装记录](cpu-dev159-installed.json)、[新旧影响](receipt-impact-dev159.json)、[双模型机理](mechanisms-dev159.json)。

[qdpc54 旧原件回放](route-domain-dev159.json)校验原归档、真实逆排和实体专家所有权。24 个业务步、8320 条有效路由的 508 个超额坐标与旧独立审查逐步吻合。99 个在本地空载的持有者，99 个伴随非有限占位，交集 52。原全量有限检查 22 侧次拒绝保留，明确排除非业务占位后 48 个故意将非有限放入有效域的对照全部拒绝。原件无真实概率值，使用指示值重建，未新增写入或命中。第 13 行按分数行计，换员和仅重排须匹配干净对照。

四成员逆序、漏秩、真实参数变换和跨代拒绝是 CPU 证据，GatherRoute 尚未在真实业务安装调用。下一步按实际分支接线，保留 TP 合并早晚两种顺序与 DP 列归属。124 19:04 复核两卡 OK，/home 70 GiB，末窗归档 SHA 与本地相符，无本任务控制器。

## dev160 · 专用实例第 7、13 行接线

代码 9247254f，wheel SHA256 `be68d997fff12bc286c393a4b46fa4763d2cd29644bcba5126872d897d07c621`。源码 1585 项通过、2 项需目标环境。两次独立构建一致，[离库安装](cpu-dev160-installed.json) 11+499 项通过，校验清单改动被拒绝。上版及两套历史制品升级与回退通过。见[两模型契约](mechanisms-dev160.json)及[影响复核](receipt-impact-dev160.json)，覆盖 49 个历史制品和 196 个关联项，未给新制品自动签认。

单 API 双引擎的 q4-ep-routes 显式限制第 0 层。仅在真实 AllGather、非哈希已审分派时接入。按调度有效位置、分数、选择、W13 和 W2 实参、真实逆排列与合并、回传与本地读者重建，分开记录有改动的步骤、路由对与读取。第 13 行改变分数仍须用干净对照判定实际换员。修正 query 错把 Worker 序号当作引擎号的情况。四成员列组和回程仍为 CPU 证据，.84 业务类、有效 SP、MC2、AllToAllV、融合及真实 ELF 均分列待验。下一步 qprod160，先核预检，保留原生入口、前缀、异步和容量 8。

## 12-19 19:35 · qprod160 目录首错

qprod160 已释放。双引擎和真实 W4A8 启动成功，两个 Worker 各选中第 7/13 行。dcat list 首错 SERVICE_READER_ROLE，目录把路由读者限成投影角色，0 次 inject，0 个业务请求，无写入及恢复资格。 [首错与释放](qprod160-review.json)保留 list 的退出码 5 和 status_unknown，唯一操作为查询目录。启动和初次空闲审计同代，退出时接收、在途、未结束均为 0。容器正常退出并移除，守卫 40546 已结束，0 次 ATK 操作，卡 2、5 空闲健康，/home 剩余 70 GiB。原件 /home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod160/evidence.tar.gz，SHA256 e2c804f8d587912de7dfd34699f1c8d9a498d829b4a9c1971e506bae6f0c9047。工具 f6e52aa2 回放 qprod133、qprod154，仅复核工具摘要变化。用 qprod160 启动原件复现目录拒绝，修复路由读者及查询固定身份，离库验证后按影响补测第 7、13 行。

## dev161 · 修复路由角色与目录的冲突

代码 701527e0，wheel SHA256 4fa5f35fce2a07be920f8fc3f208c5a2b9c477ab937ff5b49907878c7c65b225。源码 1590 项通过，2 项依赖平台。两次构建一致，[离库安装](cpu-dev161-installed.json) 11+500 通过，上版和两套历史制品回退完成。[同一启动原件对照](qprod160-catalogue-replay.json)以原有对象的只读回执复现 160 的拒绝，161 的 list/show 及模拟活动查询区分合并实参与选择器输入，未运行 NPU 业务。保留 qprod160 首败。

[影响复核](receipt-impact-dev161.json)仍按现场版本及实际读边判断。四成员许可复核 cb66e44d 采用实测 TP、EP 顺序和独立启动身份，检查每个本地映射及绑定摘要。CPU 不证明黄区授权或命中。qprod161 输入各工具和样本与 qprod160 相同，仅变更安装制品和构建记录。

## 12-19 19:55 · qprod161 首次查询失败

qprod161 双侧 list、show 和第 7 行 dcat inject 已过。首个 query 与 clean 均退出 5，DP2_EP_STATUS_INCOMPLETE，均为 status_unknown。隔离本代，两侧实际改写、消费和在线恢复未证，不重发。 [原件索引](qprod161-review.json)。两侧初始各 15 个绑定，首题 ON 和基线 token 一致。查询回执缺 Worker 原始原因，不能倒推实际调用或回滚。清理命令在状态检查阶段拒绝，退出时仍见 open 标记。退出回执接收、完成各 2，未结束 0。控制器收尾移除容器，守卫 159487 已结束，未动 ATK，卡 2、5 实际无计算进程或句柄且健康，/home 余 70 GiB。服务退出不计 clean。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod161/evidence.tar.gz`，SHA256 `a736bfe2a278f0aef957cb90d7636ffc62102cec9ab14249c168e7fc8e1ee181`。离线复核首错屏蔽与状态保护，定位实际绑定和两侧阶段，保留完整拒绝。独立继续四成员执行器。

## dev162 · 失败步、全员状态与清理边界

代码 5bc377d7，wheel SHA256 c64836ff752957dab9eee6621850c08a0f719b999868e99eaedbc2cf3a811d54。源码通过 1601，2 项依赖目标系统。[离库检查](cpu-dev162-installed.json)通过 11+503，完成上版与两套开发包的安装升级和回退。保留 [qprod161 首错](qprod161-review.json)。Worker 将首次观察异常的步骤、阶段、函数和行号与正常返回标志一起留存，不抓取张量。失败步不补作成功记录。只有同代、各成员同步、观察结束且返回、未持有持久改动的明确临时失败，才能继续原 owner 的清理核验。不明状态关闭专用入口。正常卸载、真实缓存失效、逐成员恢复和新请求仍须另证。

[变体差异](receipt-impact-dev162.json)和两张 41 行台账关联原始范围。qprod162 与 qprod161 模型、参数、样本、验证工具相同，仅变更 wheel 及其构建记录。当前为双卡、首层、AllGather，未计四卡或整模型通过。离线对照 77410098 只在同服务相同输入、完整无复用首步和门控分数逐行一致时比较逻辑换员，不作为 OFF 或回答因果证据。

## 12-19 20:20 · qprod162 首步合并与清理回执

qprod162 首次 query 成功取回两侧首错，第一步反排合并前均拒绝 EP_ROUTE_UNPERMUTE，尚未调用改写，零命中。清理另报 SERVICE_ROUTE_BINDING，客户端退出 5，不授予在线恢复。 [原件索引](qprod162-review.json)。两侧初始各 15 个绑定，首题 ON 和基线 token 一致。两侧都完成业务返回，观察步骤已停止，合并前组合条件中具体哪项不符尚待核。开关阶段各有双侧前缀重置日志。clean 在生成环境摘要时取不到已卸载的绑定，回执不完整，缺逐秩证明及全新恢复请求。退出仍留 open 代际。退出回执接收、完成各 3，未结束 0。控制器收尾移除容器，守卫 315028 已结束，未动 ATK，卡 2、5 实际无计算进程或句柄且健康，/home 余 70 GiB。服务退出不计 clean。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod162/evidence.tar.gz`，SHA256 `62c7ee603a35221c7cef4a95d81a132d4c4a154a370f4c3a3a6dc0228147db1f`。先离线复核反排的原始权重、索引和临时读者，修复清理后描述依赖已释放绑定的问题。仅对修复影响项重新验收。

## dev163 · 反排列的真实读者和清理回执

提交 23ca487a，wheel SHA256 bcf936d10184595ca3df19b7b9273a6c9dfc47708f691aa856944052886aff0f。源码通过 1608 项，2 项需 Linux 环境。[离库安装](cpu-dev163-installed.json)、[双引擎工具](paired-requests-dev163.json)和两套开发包的安装升级、回退已核。四成员执行器 eced79af 用 8181 专用实例声明的模型别名核实请求、每份回包及关闭前的同代身份。原 qprod161 的两份蓝区请求只有模型名不同，也按范围拒绝。真实业务类和四卡回程留待现场。

[qprod162](qprod162-review.json) 的两秩首错均在合并前，未保留分项输入。第 7 行在真实反排入口读取的 BF16 概率按有效行逐字节核验，有限值、正负零、索引和 W2 投影均须吻合。已证无效位置仅允许同一坐标 NaN 的载荷差异，实际收到的非业务行在改写前后仍须逐字节一致，记录行号和数量。第 13 行独立验证内层选择器输入。失败发生位置按子项报告，不以构造示例推断上窗实因。

[离线回放](merge-replay-dev163.json)使用 qprod162 启用和状态原件，回放清理后的旧描述缺失，改由控制锁内同代绑定先生成环境摘要。原件中的启用摘要与回放一致。关闭模拟不证明设备恢复。8 组构造对照、40 个拒绝只验证判据。下一窗口保留原启动和操作顺序，须独立确认逐成员消费、干净退出与新推理。[审查范围](receipt-impact-dev163.json)与两张逐行表沿用相同索引。

## 12-19 20:43:00 · qprod163 已结束

Qwen4 单 API DP2×TP1 EP2 首层 AllGather，两项各 dcat 与蓝区 CFE 共四个周期、每周期四波，均有重复实改、双侧消费、clean 后同题 token 相同和空闲审计。第 7 行实际取消 363/357 个超额贡献，第 13 行各改变 728 个有效评分行。原始审查首错 EP_ROUTE_STATUS，经 d2ae516e 依照实际已聚合回执离线重放通过。 [逐周期核对](qprod163-review.json)。原件 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod163/evidence.tar.gz`，SHA256 `0e7d4f276760ecca7e63f687f8d7350f3bfeee0e02f16bc2724899f8be4d163f`。守卫结束，清理回执、服务退出和容器移除已核，2、5 健康无占用，/home 余 70 GiB。本次停 ATK 数 0，没有重启服务或授予资格。继续 8181 四成员第 2、21 行实际 W4 码及尺度读者与回程绑定，补错代和部分失败。首层双成员不外推全层、EP4 或现场 ELF。

第 7 行四波的全域实改依次为 47、47、109、160 和 47、47、109、154。CFE 第二秩没有超额目标，实读 34 次，空载侧收到远端路由 839 对。第 13 行各波为 104、104、208、312 个真实选择器输入行，TP 副本不另计。每次最终排空多出的单步均无业务。第一波的基线、开启、清理后 4 个 token 均相同，未计为分布或全部请求逐位一致。

[四组选择器对照](qprod163-contrast.json)均为同层同输入、同引擎、101 个位置，原始 gate 逐行一致。以第 7 行中未改动的上游选择器为对照，每组 99 个位置发生集合变化、2 个只有顺序变化。这个对照不属于 OFF。[占位行复核](qprod163-padding.json)逐秩仅无效行发生 BF16 NaN 位型差异，四次末 query 每秩分别 320、312、304、320 处。该事实不能还原 qprod162 未保留的操作数。

首份离线检查错误地期待清理准备中仍保留未汇总回执。`PairedControl.rpc('status')` 实际先调用 `join_ep`，再由调用者登记 `prepared_workers`。审查改为逐秩复算并要求已汇总的每项结果一致，含重复路由、错计远端、待合并及错摘要反例。26 项工具测试通过。已按同一份 SHA 离线复核，未另开窗。

## 12 月 19 日 dev164 · 四成员已写区的 W4 读者

产品 `6f9f35fd` 复用 AllGather 派发和回程，按两引擎的有序 TP 列校验专家持有者、有效槽、实参和本地读者。保留空载侧接收远端任务。支持对已声明需重启的写区做消费核对，未开启服务写入或重启。首次构建漏装 `service_ep_column_call` 被依赖检查拦下，`332be1f7` 补齐清单后[双构建](build-dev164.json)一致。

[源码 CPU](cpu-dev164-final.json) 1615 项通过，Linux 专项 2 项未跑。[离库安装](cpu-dev164-installed.json) 11 项及补充 511 项、[双入口回放](paired-requests-dev164.json) 50 项通过。完成[前版升级回退](lifecycle-dev164.json)、[Q4](q4-upgrade-dev164.json) 和 [V4.1](v41-upgrade-dev164.json) 旧包隔离检查。四 Worker 仍限 CPU。下一步将 qprod163 两项按实际有消费的成员和波次接入机理表，再接四成员临时量化读者。保留单 API 及现有业务中间件，未获准的现场操作、重启和发布不执行。

## 12 月 19 日 · qprod163 双入口归档与 dev164 差异

[Qwen4](q4-trace-dev164.md) 与 [V4.1](v41-trace-dev164.md) 各 41 行。[运行证据索引](variant-trace-dev164.json)保留 115 条量化范围对照。[历史差异](receipt-impact-dev164.json)关联 50 份既有 wheel 与 198 对入口记录，Qwen4 98 对涉及 30 行，V4.1 100 对涉及 28 行。包含局部、部分机理和效果代理，不能据此签发 dev164。[构建原语](mechanisms-dev164.json)与两表各 35 个具名变体的计算和闭包已交叉核验。

[原件复核](installed-reviews164.json)新增两项，只适用 qprod163。第 7 行按部分机理登记，超额项在反排列操作数丢失，不能代替整行 MLP 清零。第 13 行只对已记录的非哈希路由量化及真实换员定级，保留原始 V4 包缺件。逐成员命中和实读分列，反例及既有审查工具测试共 54 项通过。下一步接入临时量化的多层 AllGather 实际回程，保留旧双卡证据和不可见的融合分支限制。

## 12 月 19 日 · dev165 临时量化四成员回程

`056c8dd1` 已接入两引擎、四个有序 Worker 的 W4 路由专家 AllGather。显式选择 `q4-ep-stack` 的七个临时变体。用当步逻辑位置、各 DP 列原槽、物理持有者、真实读参、回程裁剪及 TP 读者核对，单次安装覆盖 40 层。W2 的融合前浮点生产不可见，保留限制。CPU 包括槽 31、空载侧远端计算、两种共享支路顺序、读者及代际不匹配拒绝。未证 MC2、AllToAllV、FusedMC2、MegaMoE 或现场。

[源码测试](cpu-dev165-final.json) 1625 项通过，Linux 专项 2 项跳过。[双构建](build-dev165.json)一致，[离库](cpu-dev165-installed.json) 11 项与补充 517 项通过，[原双入口回放](paired-requests-dev165.json) 50 项通过。[前版升级回退](lifecycle-dev165.json)、[Q4](q4-upgrade-dev165.json) 和 [V4.1](v41-upgrade-dev165.json) 旧包隔离完成。此次无设备使用，末窗仍为 qprod163。下一项核四人组分波取证容量、许可、双入口和回执复算，保持 8 MiB 通道限制。合成负载只用于预算，不授予设备资格。

## 12 月 19 日 · dev166 独立四成员验收和分段回执

`e2c2c228` 已接入单 API 双引擎的校验和执行器。四成员显式请求路由专家与普通投影的命令同名时，以启动实绑、作用域、版本、过滤和逐人许可区分。按真实 DP 列的帧表复算源位置、反排和物理槽。第 10 行共享尺度在同一专家输入内核对编码变化与尺度变化的交集，再按波汇总。[dev165 离库](paired-stack-dev165.json) 55 项通过。

`b152add8` 对有效逻辑 TopK 和原位概率核对共用同一份实现。回执仅对专用四 Worker 临时专家路径分段，约束见[决策](decisions.md)。[压力样例](wire-stress-dev166.json)沿用 qprod154 两入口的调度帧、有效批和反排。四成员列数据与通信采样为合成，dev166 安装后离库独立复算四份回复逐字节相符。真实 [Linux 本机套接字](linux-socket-dev166.json) 在 124 的 `/home/dcat-q38-full-20261201/dcat-ep-wire166`，查询、清理各一次，响应 92,182,929 和 92,183,285 字节。只接合成控制器，未启用插件或启动模型。临时套接字已移除。21:28:41 观察到 2、5 为 OK，无计算进程，/home 余 70 GiB。无新设备窗口。

[开发构建](build-dev166.json) SHA256 `75b7afe96f472c3f61f3b9134ff2015036f9fc4ea196c1ed510d4b6d68303311`。[源码](cpu-dev166-final.json) 1635 项通过，两项 Windows 跳过已在 Linux 单独通过。[离库安装](cpu-dev166-installed.json) 11 项与补充 522 项、[专用工具](paired-stack-dev166.json) 59 项通过。[前版生命周期](lifecycle-dev166.json)、[Q4](q4-upgrade-dev166.json) 和 [V4.1](v41-upgrade-dev166.json) 升级回退通过。各测试集有重合。

[机理定义](mechanisms-dev166.json)、[两表索引](variant-trace-dev166.json)、[Q4](q4-trace-dev166.md)、[V4.1](v41-trace-dev166.md) 与[历史差异](receipt-impact-dev166.json)已重核。两表各 41 行、35 个具名变体，198 对旧入口记录保留原适用范围。下一步接第 2、21 行持久写者的四成员准备、核对与终态隔离。全量需重启路径未授权启动，先在新代实例夹具验证，不对现场写入或重启，不重复 qprod163。

## 2026-12-19 · dev167 写后读回和停用隔离

四成员 W4 第 2、21 行的写前表决、逐个写后读回、挂接和隔离检查已在 CPU 验证。设备末窗 qprod163，未新增实机、发布、重启或现场授权。

[构建](build-dev167.json) SHA256 `a13477eb1111501813e84d6d0ae542aa3e6391c95af81394b4e759b797b90017`。[源码](cpu-dev167-final.json) 1640 项，Windows 另跳过两项 POSIX 检查。[离库安装](cpu-dev167-installed.json) 11 和 527 项，[专用工具](paired-stack-dev167.json) 59 项。各集合有重叠。[dev166 生命周期](lifecycle-dev167.json)、[Qwen4](q4-upgrade-dev167.json)及 [V4.1](v41-upgrade-dev167.json) 旧包升级回退通过。

接入已固化的 W4 实际持有者范围与授权，覆盖 40 层及失败，不扩大快照。dev168 夹具初次将按引擎索引的映射传给有序表，报 EP_COMMIT_IDENTITY，已改用 Owners.bind 的原生顺序。现场仍待验。

## 2026-12-19 · dev168 W4 路由专家尺度的双入口与停用

在封闭 CPU 夹具上，经 dcat、蓝区 registry 两条命令入口各自完成第 21 行 40 层 W4 路由专家的发现、许可、准备、写后读回、查询和停用。每次单步含 3 个实际来源位置，合计 960 个逐层路由对，480 个由本地空载侧持有。每名 Worker 在 40 层均读到有变化的操作数。未证明最终数值贡献或业务效果。停用只返回 RESTART_REQUIRED，入口仍封闭，未执行重启。第 2 行 INT4 码偏移只测内部协议，无公开名。末次设备窗口仍是 qprod163。[Linux 两项补测](linux-posix-dev168.json)使用同一 wheel，临时套接字与许可撤销均通过。22:25 卡 2、5 为 OK，/home 余 70 GiB，未见本任务活动控制器。

[构建](build-dev168.json) SHA256 `f6eaf823b7995587108830a572831658e439da445ffd0144cc0944c87eb59f75`。[源码](cpu-dev168-final.json) 1646 项，Windows 另跳过两项 POSIX 检查。[离库安装](cpu-dev168-installed.json) 11 和 533 项，[专用工具](paired-stack-dev168.json) 59 项。各集合有重叠。[dev167 生命周期](lifecycle-dev168.json)、[Qwen4](q4-upgrade-dev168.json)及 [V4.1](v41-upgrade-dev168.json) 旧包升级回退通过。

接着按同一安装制品复核发布前的命令回执，包括第一份提案、四份投票和读回、实读证据、两侧关流停用及不允许恢复调度的负例。核对第 2 行 INT4 与 INT8 的独立范围。缺少 .84 的真实四成员、现场业务类、ELF 与整服恢复证据。勿重开 qprod163，未批重启不可在设备开启该持久路径。

### dev168 两条命令入口的独立复算

[离库检查](paired-resident-dev168.json) 66 项通过。两条命令入口分别使用独立 CPU 夹具，复核单 API、双引擎、乱序有序组、四个启动身份、同一代际、前缀失效、40 层的物理读回及停止。缺单个成员、过时代际、命令范围变化、停用时多发恢复调度、伪造读者或滞留请求等 12 个反例均拒绝。无原始 Worker 回执只能查汇总，不认定独立读证。

下一步把第 2 行独立 W4 变体接到同一专用入口。保留未开放的普通目录与原有 W8 语义。

## 2026-12-19 · dev169 路由专家 INT4 独立命令

第 2 行 `weight.expert_i4_code_offset` 经专用 dcat、蓝区 CFE 与 40 层四成员 CPU 夹具验证。仅 W4 路由专家，有符号码加 6 并饱和。第 21 行尺度为独立任务。第 2 行普通 W8 加 96 及错误重量化不得借证。[安装入口导出](dedicated-export-dev169.json) 9 组核对通过，[Linux 2 项](linux-posix-dev169.json)通过。[夹具复算](resident-columns-dev169.json) 960 个有效路由对，其中 480 个来自空载侧承接远端。实参读取不说明最终输出改变。停止后保持关流，未重启，未证明恢复。

[执行映射](mechanisms-dev169.json)与[两模型索引](variant-trace-dev169.json)核对至本版。每模型 41 行、35 个普通目录名称。专用命令不纳入普通目录或设备通过数。[Qwen4](q4-trace-dev169.md)、[V4.1](v41-trace-dev169.md)和[差异复核](receipt-impact-dev169.json)保留 50 个历史制品和 198 对入口证据原有范围。设备末窗 qprod163 已归档释放。22:38 卡 2、5 为 OK，/home 余 70 GiB，无本任务活动窗口。

[构建](build-dev169.json) SHA256 `e55b9be962f1029ee9b22626f57158abb801dc6082b8eebbca8802cb54890935`。[源码](cpu-dev169-final.json) 1648 项，Windows 另跳过两项 POSIX 检查。[离库安装](cpu-dev169-installed.json) 11 和 536 项，[专用工具](paired-stack-dev169.json) 59 项。各集合有重叠。[dev168 生命周期](lifecycle-dev169.json)、[Qwen4](q4-upgrade-dev169.json)及 [V4.1](v41-upgrade-dev169.json) 旧包升级回退通过。

在同一次正式查询中保留有界、可独立复算的持久专家四份读者原件，补缺页、跨代与顺序反例。现有内存夹具原件不能替代正式查询证据。继续核 .84 可达分派、融合及共享输入、完整范围与重启后新代复核。仅授权 124 的 2、5，不能代签真实 EP4 或擅自重启。勿重开 qprod163。

## 2026-12-19 · dev170 四成员同次查询与原始码值重放

dev170 `6f36f29c` 已在离库安装包验证具名查询与四名 Worker 逐层记录来自同次调用。[四成员 CPU 回放](resident-columns-dev170.json)重建 960 对路由，其中 480 对由本地空载侧接收。该夹具未证明最终数值贡献。[Linux 双命令](linux-query-dev170.json)正常及强制拆页回包一致，各命令均仅接收一次状态。

[构建](build-dev170.json) SHA256 `a44d119ab07189dc7e4d037e407759ce56a5ef638de9f16cd0ea925af11860bd`。[源码](cpu-dev170-final.json) 1648 项，Windows 另跳过两项 POSIX 检查。[离库安装](cpu-dev170-installed.json) 11 和 536 项，[专用工具](paired-stack-dev170.json) 59 项。各集合有重叠。[dev169 生命周期](lifecycle-dev170.json)、[Qwen4](q4-upgrade-dev170.json)及 [V4.1](v41-upgrade-dev170.json) 旧包升级回退通过。

继续 §4.4 按专用实例停用回执核对独立新代的同一物理目标、逐层原值及保护字段，严格分开加载来源、缓存、新请求和实际恢复。未授权执行整服重启，不在两卡上代签 .84 四卡。保留 7/13、量化其他位置和通信分支的差异补验。

## 2026-12-20 · qprod170m 首层专家与同题宽度

qprod170m 首层 AllGather 两变体各双入口 16 波，三阶段 168 个应答，实际同一步 4+4。第 7 行实丢 704/717 对，两侧均读，第二成员零写。第 13 行各 1456 行。按状态四周期均已清理恢复，四个第 7 行 OFF 与基线 token 不同，保留同题无切换对照待核。 [实机重放](qprod170m-review.json)按单 API、双引擎两卡、W4 AllGather、异步、前缀配置核查。dev170 安装包保留原身份，控制、读者与恢复按 SHA 关联。每周期三阶段依次发 1、2、8、3 题，八题同一步两侧各四个请求，逐个引擎最多四个。未实证单侧八题。第 7 行丢弃的贡献里 49/99 对由空载侧处理。第 13 行[首题比较](qprod170m-contrast.json)采用另一变体改写前的选择器，两个入口分别有 99/101 行逻辑换员，其余两行只换序。不能代替未开启对照。

注入回答各变化 10、8、7、4 题。恢复分别变化 2、2、0、0 题，差异均在第 7 行八题中的索引 7 和三题中的索引 1。恢复期索引 7 的同一替代序列也见于第 13 行 CFE 开启前。本窗全部 168 个应答按请求摘要与波内序号配对，API 报告的前缀复用数均为零。内部请求摘要不能反推每个 HTTP 应答命中的具体专家。保持状态、数值和因果归属分开。

离线工具提交 `cd663549`。修正历史安装包不接收空 column_name 的工具错误，qprod163 原四个周期复算相同。新复核与相邻回归在 dev171 已安装环境跑 48 项。窗口原件 `3cc3aefd39ba0a7806d28f4ca21ebc78dff22ae55626bf531ddbfeff8a209809`。守卫 474064 于 13:03:08 结束，退出 0，未停止 ATK，两卡均 OK、无计算进程。未授予现场四卡或 ELF 资格。

## 2026-12-20 · dev171 独立新代原值只读复核

dev171 `ca69bf7a` 从旧代四份停用前后原件导出原值指纹，安装后重放第 2 行 W4 及第 21 行尺度的四名新成员，逐层比对均吻合。[离库 CPU 原值](resident-rebind-dev171.json)仅支持回放，未执行重启。[Linux 安装后两项](linux-posix-dev171.json)和[命令导出](dedicated-export-dev171.json)通过。

[构建](build-dev171.json) SHA256 `c6b5a3c3429f5f01193a706adac720b57dbe76ea8c84a67ef77712f63d2ed3d8`。[源码](cpu-dev171-final.json) 1650 项，Windows 另跳过两项 POSIX 检查。[离库安装](cpu-dev171-installed.json) 11 和 539 项，[专用工具](paired-stack-dev171.json) 59 项。各集合有重叠。[dev170 生命周期](lifecycle-dev171.json)、[Qwen4](q4-upgrade-dev171.json)及 [V4.1](v41-upgrade-dev171.json) 旧包升级回退通过。

并行接续 qprod170m 的无许可同序对照，以及第 2、21 行冷读后的新请求和全组恢复复核。仅用独立实例，不对线上服务操作。

## 2026-12-20 · qprod170n2 无注入对照及四成员新代请求检查

[同序对照及评分](qprod170m-effects.json)使用 dev170 同一安装包、原生启动参数、模型和图片，独立启动且全程没有许可、开启或清理。qprod170n 的镜像预检首错为 IMAGE_PRODUCER_PROFILE，未用设备。修正测试配置后另封 qprod170n2，原 guard 620275 于北京时间 13:24:11 结束。退出 0，未停 ATK，卡 2、5 均 OK 且无计算，/home 余 69 GiB。原件 SHA256 `ed7089be42330d97c4ddde2585b6ee440a4e2379a9a3e7adf6ab34ed1d681e11`，守卫和清单已核。不重跑 qprod163 或 qprod170m。

对照完成四轮各三遍，共 168 个回答和 48 份波后空闲记录。每轮第一遍与第三遍比较，分别有 6、4、4、4 个回答变化，合计 18/56。按请求字节、提示 token、波内顺序、choice 和前缀复用记录逐项对齐。qprod170m 第 7 行恢复时与基线不同的四条完整序列，在同题的 12 遍对照中分别出现 6、2、6、3 次。API 返回缓存 token 数均为零，不能据此认定图像缓存未复用或调度步骤相同。结果支持这些差异可在无注入时出现。未判明单次首差原因，保留状态恢复、逐位比较和数值变化三个结论。

| 库行与入口 | 基线与开启回答有别 | 基线与清理回答有别 | 同前缀可评分位置 | 开启 ΔNLL | 清理 ΔNLL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 dcat | 10/14 | 2/14 | 16/56 | −0.02493 | +0.04524 |
| 7 蓝区 CFE | 8/14 | 2/14 | 24/56 | −0.00851 | −0.03490 |
| 13 dcat | 7/14 | 0/14 | 28/56 | +0.00256 | +0.01899 |
| 13 蓝区 CFE | 4/14 | 0/14 | 42/56 | −0.05198 | −0.00865 |

三阶段合计按 110/224 个相同生成前缀与目标 token 计分，另 114 个位置从首次分歧起排除。逐项 NLL、PPL 和比值见原表。此为自由生成的可比部分，不能外推完整固定参考序列或黄区实测。

[dev171 四成员恢复请求](resident-traffic-dev171.json)在离库 CPU 回放两项原值比对后，分别模拟两引擎完成 3、4 个新请求，复核同代前后计数和全员空闲。工具 `608d6a48`。旧实例确已退出、镜像与真实加载来源、缓存代际未证，继续禁止放流。没有操作实际四卡或重启服务。

## 2026-12-20 · .84 单 API 双引擎四成员增量

[唯一计划](../../../../PLAN-v1.md)第 2.3、4.4 节登记 17 行。首组 6、18、22、30 复用 service_text 和 service_position_ops，先核预绑定、每侧有效步、头归属、融合拒绝和首读，接回专用控制和两套回执。其余按原五类推进。四卡新代私有请求单独复核，旧 8181 端口仅可模拟，不向业务端口发请求。

## 2026-12-20 · 位置和归一化 dev172

代码 `44d25f37`，专用执行器 `4ce0bb2d`。[制品](build-dev172.json)和[离库安装](cpu-dev172-installed.json)对应同一个 wheel。首次离库测试漏两份夹具，补齐后通过。四成员模拟表边界修正只改测试，设备输入未动。[早期 42 项](cpu-dev172-text.json)和[接入后 71 项](cpu-dev172-text-entry.json)有交集，不累加计数。另有 37 项冷读及重绑相关测试单独通过，未重启服务。

[qprod172](qprod172-review.json) 实际 DP2×TP1/EP2，单 API、容量 8、异步和前缀缓存开启。第 6、18、22、30 行五变体各一次 dcat 和一次蓝区 registry，10/10 完成，原件 SHA256 `432f4173851a41a9120b878beffec43586510bfe4a2c20d9e8d8c960ad4d64f9`，两卡 14:11:09 确认空闲。第 6 行两入口各 3 题跨 4096，长题落到不同引擎，三处表行分别实读 4095、4095、4095。合计 58 组，ON 26 组变化，OFF 4 组变化。同前缀且目标一致的 130/232 位置计分。第 18、22、30 两档的 CFE OFF 均在同一题第 2 个 token 分叉。按队列中 qprod172n 状态核无许可对照，不从输出单独判定残留。

接续第 14、15、40、41 行，复用原 QSA 主页写者、实际 GBSA 读者、GDN 私有窗口及逐槽读回。完整 KV 错址不借用 K 补偿，V 尾列须及时原址还原。保留单层、双卡和四成员验证的不同范围。

## 2026-12-20 · qprod172n 无许可对照已收尾

保留 qprod172 实测及清理后 4/58 个 token 序列差异。[独立对照](qprod172-effects.json)使用同版 dev172，实例、API 和 Worker 代际不同。原件在 `.codex-tmp/dcat-blue-1215-service-qprod172n/evidence.tar.gz`，SHA256 `7450084e84b8d2bdf83764b4231ad34ba7ff9c6cee5647b733a2d4eae29a4357`。10 组、90 份空闲审计，0 次许可和注入，退出码 0。14:30:19 复查 124 两卡健康空闲、容器和守卫已撤销、端口已释放，未处理其他容器。

逐题 52 组有完整三轮对照，3 组部分可比，3 组无可比轮次。4 处 OFF 差异均为 [3,4,5] 波次的第 2 题第 2 个 token，独立对照相应三轮中 2 处复现 OFF。按同题、同位置、同邻题及缓存命中长度 0 合看 24 次，出现 3 种序列各 11、8、5 次，覆盖原 4 处的前后取值。两次提交的实际调度、引擎和前缀驻留未证明相同，因果未定。保留原 130/232 评分与状态审计，不回填。

下一组 dev173 单独绑定主缓存与 GDN，先走四成员 CPU 入口和无设备预检，再按第 6.1 节核两卡及唯一手动窗口。

## 2026-12-20 · qprod173 已释放，GDN 许可前复核

保留首错 `IMAGE_TEXT_UNBOUND`。14:37:22 起，14:46:09 守卫结束，14:46:25 核实卡 2/5 释放。两名 Worker 启动时第 15 行均报 `ALIAS_LAUNCHER_NOT_LOADED`。第 14、40、41 行只读候选存在，没有发许可或写入。原件 `.codex-tmp/dcat-blue-1215-service-qprod173/evidence.tar.gz` 的 SHA256 为 `1ccfae89ae74a0ce3a700394d7338477c1bc63c25b0b0f795370a884c4117d9f`。dev174 修正该首错，保留首次发现和真实解码后同代的独立回执，未满足条件的目标不发许可。

按 PLAN §4.4，3、24 和 7 的 MLP 变体核各引擎局部业务、共享专家切分和真实采样计数。词表 12、19、23、39 使用历史 qh27、qo28、qn29b、qx35 的真实 TP2 机理资料，按新增风险复核。DP2×TP1 缺少跨秩词表汇聚，无需为这四行重开 TP1。两组真实 TP2 与现网业务类均留现场核实。

## 2026-12-20 · qprod174 许可前超时，dev175 同轮独立预检

qprod174 的两个 EngineCore 均完成真实 Qwen4 W4A8 装载。启动时 GDN 库仍待正常解码加载。首次送入 7 个请求，在测试器读取 HTTP 状态行时出现 `TimeoutError: timed out`。未取得完整解码回执，未运行授权、开启或注入。两侧初始审计无 owner、无挂钩，守卫结束，15:12:19 核实 2/5 无计算进程、端口无监听，剩余 69 GiB。本地原件 `.codex-tmp/dcat-blue-1215-service-qprod174/evidence.tar.gz`，SHA256 为 `f9bfe8378f1d0821a9d115781d639468e4f321e1beedab1c503733e0ef361c57`。该结果不能判 GDN 运行时可用性。

dev175 的 `qprod175c` 先做无设备安装检查。复核与 dev174 的 GDN、主缓存、页槽及绑定文件，五份内容一致。把既有单题 6 的预热移到解码组之前，再审计并发 7 题后的实际映射，140 秒请求限时和 3600 秒控制器不变。按同一原则保留初始与延迟绑定证据。当前状态、授权和卡位以 queue-state.json 与远端控制器为准。

独立的 `q4-dp-roles` 仅涉及共享专家 Gate、第 7 行按位置清零的 MLP 变体和 Qwen4 分类采样。离库四成员受控测试覆盖两组独立请求、合法空片、读者变化、重复计数和业务交付。尚需实机，不能推至 EP4、V4.1 指数采样或第 7 行专家超额。

### 12 月 20 日 · dev175 双引擎

[qprod175c 归档复核](qprod175c-review.json)已结束，8 个入口周期完成，状态恢复和输出差异见 [decisions](decisions.md)。第 40 行核完整 KV，6 和 4 是两侧命中调用数，每侧均有 6 对地址和后读。14/15/40/41 已有双引擎实测，四卡按实际分支留待现场。首次启动校验器漏收 q4-dp-roles，qprod175r 无设备首败，dcb19adc 修订后原包另封 qprod175rb。15:37:12 启动，原守卫 1574913，截止 16:37:12。先核 queue-state.json 和实际守卫，不重复开窗。工作目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod175rb`。只按已核 clean 和审计结果推进。验证器用 .codex-tmp/artifact-dev175-audit/helpers.json，变更的封包脚本另查 cpu-dev175rb.json。

[12/19/23/39 历史实收](vocab-history-dev175.json)供四成员迁移复用。两组独立 TP2，DP2×TP1 不能补跨秩汇聚。第 3 行、7 的 MLP 及 24 先实测双引擎，专家超额、V4.1 指数噪声不并入。

### 12 月 20 日 · qprod175rb 结束及 dev176

[角色六周期](qprod175rb-review.json)已按 dev175 离库复核。15:50:07 守卫结束，15:50:19 卡 2、5 健康、无进程，任务容器与端口已释放，/home 余 69 GiB。无在途任务，不重开。封存原件在本工作树 `.codex-tmp/dcat-blue-1215-service-qprod175rb/evidence.tar.gz`，远端同名目录位于 `/home/dcat-q38-full-20261201`。不要与 qprod175r 预检拒绝混用。

[dev176](build-dev176.json) 已接四成员词表组、GDN 解码后重新发现及拒绝漂移。[离库检查](cpu-dev176-installed.json)与[四成员专项](cpu-dev176-text.json)已完成。词表需真实 TP 汇聚，双卡 DP2×TP1 不具备该边界。优先复用[单组 TP2 原件](vocab-history-dev175.json)。下一项按 §4.4 接 26、28 的有效行、头分片、同位置首读者和恢复，再接 38 的两个独立 TP 业务归约组。所有四卡上机和黄区真实 ELF 项仍待验证。开窗前重查队列、守卫、健康、独占和授权。

## 2026-12-20 16:22　qprod177 已归档，接第 38 行

[原安装制品](build-dev177.json) 对应 c220bf09。离库 [11+551](cpu-dev177-installed.json)、[四成员专项等 40 项](cpu-dev177-text.json)，[既往 TP2 对照](attention-history-dev177.json)。124 卡 2、5 已释放，16:19:09 核对两卡健康、无进程、无本任务容器或守卫、19729 无监听，/home 余 69 GiB。未安排自动开窗。原件在本树 `.codex-tmp/dcat-blue-1215-service-qprod177/evidence.tar.gz`，SHA256 `e95bf387f478d644c69b0fa8479cc560da274af018a1c53a3388f8c6bda0d5b7`。124 对应目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod177`。

[双入口复核](qprod177-review.json)与[同题对照](qprod177-controls.json)已留档。按 §4.4 接 dev178 的 TP2 奇数补位和第 38 行。蓝区双卡可核 DP1×TP2 的 SUM 或 DP2×TP1 的调度，后者没有目标归约。复用 qtp64c 与独立 qtp66m，按代码影响决定补验。任何下一窗先查在途、授权、卡位、健康、空间和释放条件。四卡及黄区 ELF 未验。

### 2026-12-20　qprod178 收尾与四成员验收

16:47:27 复查，卡 2、5 正常空闲，容器与守卫已退出，未处理 ATK，/home 余 69 GiB。制品 9316205c，dev178。归档 `.codex-tmp/dcat-blue-1215-service-qprod178/evidence.tar.gz` SHA256 `a05c55e3258110c7b999b0097b59000ebabdd54b92adae2c14db42daf235aceb`。见 [通信复核](communication38.md) 与 [双入口](qprod178-tp-entry.json)。无设备续窗。

继续 §4.4 单 API、双引擎的四成员实际命令采集、原 ELF 兼容映射及同代回放。六类文字任务含迁移 17 行及第 7 行 MLP。保留旧蓝区准入工具与历史范围，.84 实机、实际业务中间件、符号实调及四成员恢复均待验。

### 2026-12-20　dev179 单项尺度验证与入口

代码 73f40800，安装 SHA256 `7591f4634dd8cc395bbffd33680ad9fddd7842f9ec99c6178c04c8fe62861c92`。见[命令与配置清单](paired-dev179.md)、[镜像核验](paired-images-dev179.json)。Qwen4 A2 设备窗 qprod179 于 17:21:01 手工启动，PID 2217986，截止 18:21:01，124 目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179`。17:32:28 正常结束并核验释放，未停 ATK，两卡健康无占用。已取回[原件复核](qprod179-review.json)和[导出命令对账](qprod179-coverage.json)。[实时断点](queue-state.json)无在途窗口，不重复开窗。

四成员采集器 `tools/service_validation/paired_text_io.py` 复用既有独立入口、已安装命令、正式原语和回放。按既有职责继续核对专家、QSA、视觉与重启任务。实例、作用域、原始 ELF、实际中间件与用户栈均需分列证明。

### 2026-12-20　qprod179s 共享尺度的分波复核

[本次设备审核](qprod179s-review.json)和[同波原件复核](paired-image-replay-dev179.json)均已完成。124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179s` 由守卫 PID 2400169 于 17:49:54 开窗，截止 18:49:54。18:02:04 正常结束，18:02:17 复核两卡健康空闲，专用端口、进程、设备句柄、容器与守卫均已释放，未停 ATK，/home 余 69 GiB。本树 `.codex-tmp/dcat-blue-1215-service-qprod179s/evidence.tar.gz` SHA256 为 `b14d3b2a28b8eea4d33cca93f3f4e34206e60e04439caef676a6cd1136bc05f4`。

沿用上节安装，仅选普通 QSA 共享尺度。两代均为第三波首次共同改码改尺度，先前两波无命中。双入口均完成清理和审计。两个引擎各自的本地 rank 0 记录绑核冲突。只读核原件，不重排该窗。继续 §4.4 四成员离库工具与独立重启型的证据边界，不自动启用和续窗。

### 2026-12-20　验收程序离库起点

`cbf850ab7` 保存 qprod179s 及前述五窗回放。客户端源码与 [A2/A3 无设备检查](paired-client-dev179.json)单独留存。124 两套参考镜像日志在 `/home/dcat-q38-full-20261201/dcat-dev179-client`，无遗留容器。控制器未启动。先复核非规范排序许可原件的命令采集，再核两项重启型的停用和新代证据。

### 2026-12-20　原始许可与重启型复核

上个提交 `71e3fa8cf`。本机 `.codex-tmp/paired-client-dev179c/` 和 124 `/home/dcat-q38-full-20261201/dcat-dev179-client-c` 保存[本次离库验证](paired-client-dev179c.json)及日志。客户端增加 audit-held，操作说明见 [dev179](paired-dev179.md)。两镜像 CPU 检查容器已撤销，/home 余 69 GiB，未使用 NPU。qprod179s 为末窗。继续按实际 show、query、clean 和最终审计关联原始版本与读者。

### 2026-12-20　原件增量复查

验收工具提交 `ebeb2dfca`。从 [paired-prior-dev179.json](paired-prior-dev179.json) 追溯到未改动的绑定索引与各窗原始 SHA。10 个归档都在本树 `.codex-tmp/dcat-blue-1215-service-<窗名>/evidence.tar.gz`。使用 tools/service_validation/paired_prior.py 的 supplement 只读传入原绑定路径及各窗 review、tar.gz 路径对。首次错误见决策记录。下一项按原有两表追溯工具复核 dev169 以来当前 Qwen4 方法、原语与部署绑定的差异。未开新设备窗。

2026-12-20　[两参考栈离库升级](paired-upgrade-dev179.json)已完成，原始日志与 SHA 留在 `.codex-tmp/upgrade-179a` 及 124 隔离目录。测试容器已释放，无设备窗口。下一项按 §4.4 分清专家、普通投影、缓存状态转换的实际运行函数，按 §6.2 核历史版本差异，保留 dev179 原件。

### 2026-12-20 18:54　qprod179q

在 `a267bc8c0` 封存六项验证选择，原 dev179 wheel 与服务命令未变。前检保留完整目录，只签六个非共享临时项，复用 qprod179s 的共享尺度。124 卡 2、5，`/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179q`，守卫 2777971，子进程 2778526，开始 18:54:30，截止 19:54:30。只读查看 bounded.jsonl、device/state.json、device/trial.log 及原始响应，按现有守卫审计与释放。实时状态以 queue-state.json 为准，禁止重复启动。并行做 44 个组合的计算、读者、控制及恢复差异和范围比对。保留两项专家重启、.84 实际 ELF 与四成员待验。

### 2026-12-20 19:10　qprod179q 已释放

12 个周期已审查，见[逐项双入口](qprod179q-review.json)和[命令与请求复核](paired-image-replay-dev179q.json)。复用 qprod179s 同批共享，普通临时 7 项及独立普通尺度 1 项有 dev179 同安装蓝区实测。当前 [11 个原件归档的增量关联](paired-prior-dev179q.json) 覆盖 29 个组合、66 个周期，加上已绑定的直接引用有 42/44 个组合的历史证据。不可把这 42 项计为同版或四卡通过。

守卫及子进程已退出，容器退出码 0 且已移除。19:10:43 复核卡 2、5 均健康，无计算进程、设备句柄或本任务监听，/home 剩 69 GiB。本窗未停 ATK。归档 SHA256 为 b139180db3dcc6a70452fed2bed70b7ba0e66d5d7a155d526c98cfed7fe9020a，保留原站目录及本地 .codex-tmp 下同名目录。已解除本窗隔离，未续开。下步按 §6.2 逐组合判读计算、直接读者、控制与恢复差异，另核默认适用域和此次实际范围。

### 2026-12-20 19:19　qprod179e

普通 QSA 窗收尾已提交 bb12a1973。专家侧与 qprod113 相比，调度容量、来源页、PacketSession.prepare_packet、组校验与回传已有变化。沿用 dev179 wheel 和同一验证器，只换任务配置，排除已取证的共享尺度及两项重启型。前检清单与 qprod154 一致，几何检查与 qprod113 一致。六项顺序由本版 EP_INPUTS 确定，9、10 逐行、11、20、37、31。输入 SHA256 为 27b480ed6eb707f0b7e4a1d56da953aac99ad7a2564f64baf2f76d4a6e67b84c。124 目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179e`。19:19:19 手动一次，守卫 2946304，子进程 2946834，截止 20:19:19。按起始时间、实例与 queue-state.json 核对，禁止重复启动。

### 2026-12-20 19:49　qprod179e 已释放

19:19:19–19:49:30，守卫及服务退出，本窗未停止 ATK。设备容器返回 0。19:49:49 核对两卡健康、无计算进程及设备句柄，无本任务控制器与监听，/home 余 68 GiB。原件存于本树 `.codex-tmp/dcat-blue-1215-service-qprod179e/evidence.tar.gz`，SHA256 为 6cb3729cddda01bf97217ace39bfaf093973c797590416f97074159a7c7ec3e8，远端副本在同名任务目录。原始设备索引 af9f76649c8ee1fdc20997bec9c36d89edff08d2d59bd7322f7f1104ff99b59e。安装制品与 qprod179q 相同。

[12 个周期](qprod179e-review.json)和[真实分层消费](paired-expert-coverage-dev179e.json)已核。[本版差异](paired-impact-dev179e.json)关联 44 个任务组合及 61 条组合与历史版本记录，实机资格不变。下一项为同版单 API 视觉，沿用 qapi59b 的七图。仅变更本窗任务配置，单独预检，不自动接续。

### 2026-12-20 19:56　qprod179v 单 API 视觉

上窗收尾与 44 组合差异已在本地 a8196a547。前检和两次资源核对通过，未占用其它设备。手动守卫 3200163，子进程 3200860，开始 19:56:54，截止 20:56:54，容器 512dc9250eea。124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179v`。本窗设备 2、5，原 dev179 实权重、双 EngineCore 各 TP1、EP2、单 API、原七图，32、16、17、20 各 dcat 和蓝区 registry。输入摘要 27188970ba4846096fe62b1779dfe810c2bb2dc1c933ada56775432ec2e24925。只读查 bounded.jsonl、device/trial.log、device/state.json、device/release.json。守卫负责到期和释放，不自动重启、重开或重复写。当前状态以 queue-state.json、PID 归属和原件共同核对。

### 2026-12-20 20:10　qprod179v 已释放

19:56:54–20:10:14，控制器与守卫已结束，设备容器退出码 0，已移除，未停止 ATK。20:10:36 两卡均 OK，计算进程及设备句柄为空，无本任务监听，/home 余 68 GiB。远端与本树 `.codex-tmp/dcat-blue-1215-service-qprod179v/evidence.tar.gz` 同摘要 42239379584b0e74cfebb95780f210fbafe59f2ea4951c7f51938d5e923de19c。设备清单 6070992f55808ac001d2967e479eb033f730ec9237be732d11c88023994d6c19。

[8 个周期](qprod179v-cycles.json)和[逐步读者](paired-image-replay-dev179v.json)均已核，16 题恢复 token 一致。[复现验收工具](paired-provenance-dev179.json)固定原提交 ebeb2dfca，开发版与封存版独立。下一项为第 26、28 行在 dev179 下的有效行与读者变化。先核 CPU 演练首错与离库重验，再做独立前检，不自动接续。

### 2026-12-20 20:20　qprod179a 已启动

视觉收尾及旧归档配对回放见本地 ec3a77299。仅复核 Qwen4 A2 26 私有残差、28 分母重放。输入摘要 7cbd9643b01519dff7b6729e25f08ecddf659f3445030c9ec4300f0587d2cb47，配置和波次同 qprod177，代码及范围核验为 dev179。原生单 API、两引擎各 TP1、EP2，容量 8，保留前缀及异步。原守卫 3354657、子进程 3355221、容器 d77461a5c508，20:20:19–21:20:19。仅在 124 的 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179a` 查 bounded.jsonl、device/trial.log、operations、state.json 与 release.json。本任务卡 2、5，守卫负责释放，不自动开新窗。退出后先核守卫、空闲、归档 SHA 和逐代清理，再复核实际读者和效果。

### 2026-12-20 20:32　qprod179a 释放，补同题无写对照

守卫于 20:32:36 结束，未停其他容器。20:32:50 卡 2、5 均 OK，无句柄及计算进程，/home 余 68 GiB。归档 d6e061590447a33bce4dc026e89d35b412c39e2984964d1cfc71e73026406af1，[复核](qprod179a-review.json) e64b62b4c8ff7f9767b067780ff43086deb44c04ce083eeea4db4f3ac90b9703。两侧末态无 owner、请求、绑定或租约，四次闭环后 3/24 回答有同题第三位分歧。先核独立无注入对照 qprod179n，保留 qprod172n 和 qprod177，禁止重发主窗。封存输入 1a5db27dfbfc59ad903d684bd078340894fd85cf886534cded5b11b339fa188d，原 wheel 和参数保持，仅验证器与 profile 变化。

### 2026-12-20 20:38　qprod179n 无注入对照

本地 8b3f832ef。124 上 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179n` 的守卫 3481156、子进程 3481698、容器 05d916fc630d，20:38:45–21:38:45。与前窗的 precheck.json 均为 8b69a550d3eb40c1923096b68aabcacda87cbd04ff06015916a653438df5f036。离库 43 项通过，未跳过。只查 bounded.jsonl、device/trial.log、plain-*.json、state.json、release.json。原进程负责正常退出，禁止重发和授予许可。结束后复查 2、5 号卡、守卫与端口，归档并对齐主窗和无注入对照，核真实提交次数、同代全员空闲与全部响应。

### 2026-12-20 20:57　无扩展对照接续

qprod179n 守卫于 20:50:22 正常结束，20:50:36 复查双卡正常、无占用，未停止其他任务。归档 SHA256 为 301973ad3eac324261df68e05b5c0f46162e894be9fe7a0adde117f582b907cb。[同题回放](qprod179a-effects.json)保留 72 个回答和 36 波无许可审计，组内差异仍须与无扩展对照分开核实。

新窗 qprod179u 仅作无扩展对照。远端目录 `/home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod179u`，守卫 3601659、子进程 3602157、容器 c7867fd313dd，20:56:21–21:56:21。核定输入 SHA256 为 a62c9f1f292b909d4bf27a22b59da556ac9753d150fa9429dc74fa450a2c5a18，预检 b2f192a35b5dbbbecefb10b97c970a9e82ebb4556f43cfa077f145e0e6c97347，离库 60 项通过，跳过 0 项。单 API、双引擎各 TP1、EP2，模型与 qprod179a 相同。移除 Worker 扩展和测试中间件，未安装随输入封装的 wheel。只查 bounded.jsonl、device/trial.log、plain-*.json、state.json、release.json。原控制器到期自行收尾。核实释放后归档并比对同题前缀与缓存长度。本窗无产品审计接口，不能代签主窗清理。

### 2026-12-20 21:08　qprod179u 结束

36 波及一次预热已完成，21:08:10 守卫结束，退出 0，容器移除。21:08:25 核实卡 2、5 均 OK，设备无句柄及计算进程，无控制器或端口占用，/home 余 68 GiB。launch.log 留存非本窗容器 a34fc3187a1b 缺失提示，守卫仅有开始与结束两条记录，没有停任何 ATK。不得重开、重发或用本窗代签写入及清理。

本地 `.codex-tmp/dcat-blue-1215-service-qprod179u/evidence.tar.gz` 与远端一致，SHA256 为 0e9532e4b4ba1311eea2bd38c498a35cc13dcde50810b70d92463299d76d8e82。独立比对 [qprod179a-native.json](qprod179a-native.json) 为 107b850ce3a53ed9d349648cc871a290d1ad94a8b67202f6db9527574bae36f8。重放使用同一安装下 tools/service_validation/paired_native_control.py 的 compare，前两参为主窗与未启用窗的原归档 Window，末两参为无扩展原件及独立 SHA。不得修改原件。旧组合见[三项对照](paired-recipes-dev179.json)。

### 2026-12-20 21:20　§4.4 和 §6.2 离线交叉核对完成

沿用本地分支 codex/blue-v11-contracts-20261207。安装源 73f408005，验收客户端 ebeb2dfca，同题对照与早期汇总 4911ac9b6。当前[七项与阻断](paired-dev179.md)及[11 份输入的交叉核验](paired-evidence-dev179b.json)已更新，后者 SHA256 为 4f95d76de4d378635e6b9e3010eca428b2e2e5fb6bd8b64f409aff1211cc0dc4。按工具 INPUTS 顺序额外给出 --images 和 paired-images-dev179.json 的路径及 SHA，独立输出文件，重放结果逐字一致。[103 项离库回归记录](paired-offline-dev179b.json)为 86c5fb7b4f6bdf2deb075aff5b0f31b76ace4f5e25d4224f008ad7317c3c3cb0。14 个任务、44 个组合，实测范围和原件见 [paired-impact-dev179a.json](paired-impact-dev179a.json)。

最新窗口 qprod179u 已归档释放。无自动续窗或重试。下一个外部输入为 .84 8181 对应专用实例的实际启动与版本、四成员发现和业务中间件、ELF 只读回执，仍需相应授权。先查目标身份与真实分派，再据差异补验。重启型只在另行批准的独立实例做按次停写及新代核查。第 26、28 行若获相容独立测量条件，再按真实调度和掩码补证，不能重复同一无扩展窗口代替。无签核、无现场操作或发布。

## 12 月 21 日　四成员包完成配置复核

当前分支沿用 `codex/blue-v11-contracts-20261207`。历史复核及初版包在 `44d3bf026`，配置修订及回执在 `06a21ac86`。[说明](paired-kit-dev179.md)和[回执](paired-kit-config-dev179.json)对应外层工作树 `outputs/blue-review-20261221/qwen4-dev179-config-review.zip`，SHA256 `00f8b639ceb18ed758a44899ae7749b0445eced55e68e24308c9c3c6ad6163bd`。原 `qwen4-dev179-offline.zip` 保留为字面匹配历史，不再用于配置判断。两版 wheel、客户端和范围均一致。没有切换发布入口。

* 124 已恢复，09:52 复核卡 2、5 均 OK 且无计算进程，/home 剩余 69 GiB。qprod179u 为最后设备窗，已释放，归档 SHA256 `0e9532e4b4ba1311eea2bd38c498a35cc13dcde50810b70d92463299d76d8e82`。本轮只做无设备检查，临时容器已释放。无活动控制器或自动续窗。
* 原件位于 `/home/dcat-q38-full-20261201/dcat-dev179-review-20261221/config-a5704cb2` 和内层 `.codex-tmp/paired-config21-a5704cb2/`。以回执中的 `raw.mock_local` 指向的首次四成员夹具和实际上传摘要为准。A2 初次验收读取 JSON 失败记录在同级 `config-a5c74a90/q2-roster.log`。已按原样输入复验。Windows 离库通过，88 项回归无跳过。参考栈缺可选 torchcodec，未测视频。
* 当前优先级覆盖上段旧安排。第 26、28 行历史差异维持未定因，暂停候选 ID、调度追查和补测。常规状态恢复与全员审计不变。融合 W2 补齐后排。[现有覆盖与缺口](paired-dev179.md)未增资格。两项整服换代需另行授权。
* 现场尚未获批。下一项须先有独立获准的 .84 8181 派生实例的真实镜像、模型、原 argv、业务类、实际 ELF 和同代启动记录。依说明用 compare、config、census 验证，再按真实分派和当前授权评估逐项闭环。不得在现有 8181 或 8182 上操作。不得把两卡或合成四成员数据当作现场实测。

## 12 月 21 日　R0 离线准备完成

以 `3c43f0182` 为旧版基准，`fecf6b2cc` 为[本轮复核及下一步清单](r0-dev179.md)。[基线索引](r0-baseline-dev179.json)、[构建与依赖](r0-build-dev179.md)、[传递判断](r0-gates-dev179.md)、[普通与专家对照](r0-qsa-dev179.md)和[回归](r0-regression-dev179.json)均已落盘。本轮不切换产品、不使用设备。最后设备窗仍为 qprod179u。外层 `outputs/blue-review-20261221/qwen4-dev179-config-review.zip`、dev179 wheel 与封存客户端三者共同保留，不能按当前工作树覆盖原包。

下一执行项为 R1 第 9 行普通 QSA，先对照 `q4-dp-queries / quant.saturation` 与 `q4-ep-stack` 的隔离。按 service_catalogue、service_quant_roles、service_reader_bindings 和 projection_adapter 核唯一契约与适配器选择，先原地等价接线。将投影清单与绑定函数加入直接索引。上游 SHA 政策与 list/show 状态变化各自另验，不暗改旧基线。R0 不包含 R1 产品实施。

恢复历史输出调度追查仍暂停，融合 W2 后排。等价变化不继承新包授权。黄区实机、两项重启、自动续窗和发布均未执行。后续设备操作须重新核实时状态，不能沿用本次以前的空闲快照。

## 12 月 21 日　R1 第 9 行普通投影已完成源码及离库对照

本次从 `d47081865` 接续，代码至 `5b61aa3b1`。以 [R1 合并回归](r1-regression-20261221.json) 和 [决策记录](decisions.md) 末项为准。等价接线 `103a99c14`、`da3e4db0a`，指纹行为 `aa3cf19e2`、`5b61aa3b1`，只读行为 `c4dbbb637`，调用索引 `5a90503d5`。本地 37 个模块 261 项通过，Windows 跳过 Linux 套接字属主用例 1 项。14 个任务共 44 个开启状态为控制器离线构造，不能计作新实机周期。保留 R0 原件、旧安装包及既有设备记录。

内部开发版 `ade727d21` 的[离库记录](r1-install-20261221.json)包含两个干净构建、RECORD 资源校验、安装、升级、回退、卸载及 35 个模块的 246 项通过记录。其余两个源码测试模块依赖两版均未打包的旧展示实现。开发轮未替换 dev179 交接包及客户端。

下次在已有目标栈验证条件具备时，先核原生调度参数和全引擎回执，再对照第 9 行分离投影的真实编码、两个读者、恢复及同名专家隔离。Linux 属主用例按源码测试范围补核。运行对照限变化项。新许可须以新制品、本代绑定和成员重取。未获本轮新增设备窗、黄区、重启、发布授权。沿用 qprod179u 最后设备断点，未刷新远端设备状态。第 26、28 行历史差异深查继续暂停，融合 W2 后排。

## 12 月 21 日　R1 产品分支和持续运行

已完成本地离库复验。产品分支 `codex/blue-v11-product-20261221` 在 `2503fcc39`，验收分支 `codex/blue-v11-contracts-20261207` 合入同一产品提交。构建工具 `6cd9cbd5c`，最后验收工具 `7cace6530` 仅修正离库夹具检索目录。开发包在 `.codex-tmp/r1-qsa-20261221-182/demoncatpfi-0.5.0.dev2026122103-py3-none-any.whl`，SHA256 为 `fee2508e8a3130a4fdac06f9a1d34c7082fd68002e1415725a54285acf1a2151`。见[离库数据与复现入口](r1-product-20261221.json)及[决定、首错和边界](decisions.md)末项。旧三版原件保留，未切换产品。

同一 wheel 的 68 个模块共 524 项通过。dcat 和蓝区 registry 在 CPU 四成员模拟中各完成两种观测设置，逐轮 399 步，包含 B1/B2/B8、交替空载、长预填、具名查询及清理。第 7/13 行另核 CPU 选择、实参、回程与已有激活的具名查询。W4 持久用例为 1,367 步模拟，清理只证停止改写和继续隔离。实宽 2,048 的回传按独立张量测试，长路由使用小宽度，未运行完整模型。

**接续**　保留 qprod179u 为历史末窗，本轮没有开设备窗，不据此推断实时空闲。下一合法窗口先确认现场健康、占用、隔离、磁盘、制品和有序成员，按 §6.2 只验变更。优先第 9 行同名普通与专家路径的原生调度、真实有效行、补齐及 QKV 和索引实收，验证 B1/B2/B8、偏载、长预填和采满后持续消费、查询、清理与恢复。另核第 7/13 行真实分派、流和远端持有者。蓝区双卡不能代签 .84 双引擎四成员。确认取证容量与真实 ELF，未授权不开黄区、不重启、不发布。第 24 行默认名和旧别名的行为调整须独立验收，保留 26/28 深查暂停及融合 W2 后排。

## 12 月 21 日下午 · dev182 实机和独立 dev183 候选

唯一活动窗口以 queue-state.json 与 124 原件为准。qprod182r 守卫已结束，原件 SHA 12df5176d641d735a65e249c47fc2002f7ec8b0a1a229bd210a2d74899c1cf6c，4 周期完整，清理后 13/56 个回答与基线不同，未归因。第 9 行 qprod182q 用 614b52e2b 的单独输入和封存 dev182，守卫 937701，从 14:08:44 起限 3600 秒。未启动专家窗。专用任务的单独结果不代签同实例组合。
产品分支 fa344f2ab，验收 a07044277。dev183 双构建及离库升级回退，SHA 8c802493065853337c87c04460b848b298bacc51a73c4f9ab94b5743eb8142c2，独立于本窗，不自动换版。按 §4.4 同一会话先 9 再 21 和 20，分开支持范围、实绑、读者与恢复；第 9 行组合开始做作用域检查，三项均无单命令全位置实测。原五类不变。

## 12 月 21 日下午 · dev182 专项与组合接线

qprod182q 已审计释放，归档 SHA 9b5c777b240b3b6bcdd2295ede95ed3902e31521a589e727bed9d8523ef5ffc4，dcat 两秩 283/282 步，明细保留 96 后仍有实际读者。qprod182e 仅按原 guard 及 dev182 封件完成，实时状态见 queue-state.json。先查原件和控制器，禁止重复启动。
§4.4 先同实例 9→21→20，再用 11、18 核扩展。第 9 行真实 Worker 组合启用、合并查询、逆序回滚与恢复；分支参数来自部署绑定，验收任务不决定产品能力。第 21 行全位置 W8/W4 统一预告 RESTART_REQUIRED，关流停写不等于恢复，不授权重启。第 20 行保留同请求和有效前驱。旧分路结果、四成员回放、双卡实测与黄区资格分列。保留 W2 的不可见源缺口。产品分支 c1fd63eef 之后的开发源未封件，不能替换运行中制品。

### 14:55 · qprod182e 已释放，dev184 组合制品

124 的 2/5 均 OK，14:50:03 守卫退出，回执 completed=2、removed=true、无停机动作、无监听、无卡进程。launch.log 另两条消失容器 ID 不是本窗容器，未据此推定其归属。原件 .codex-tmp/dcat-blue-1215-service-qprod182e/evidence.tar.gz，SHA 2c6469c928ad6df81d565ab229ccc31ca29819645da02584b27d98fb758937d0。dcat 695 步、7802 有效，CFE 55 步、6427 有效。32 步明细上限后最后一波每秩新增 480 次读取。双入口均已核部署、启用、实调、清理、恢复和首波回答，无整组合或黄区资格。所有层有变更证据，未覆盖全部专家，融合 W2 浮点源不可见。审查器首错 CONTINUITY_EXPERT_DELTA 是把来源向量与整服整数直接比较；按两引擎有序向量、整服总量、每秩增量三项复核，原件未改。报告 SHA 913d90f94d32fc80929e08d2b447961df0785eeebfab1f73e0f93f9f6597407b。

产品分支 codex/blue-v11-product-20261221 04b0e27e8，验收分支 codex/blue-v11-contracts-20261207 a0a48d837。首次构建因未将 service_combined 列入安装范围失败，已在 setup.py 补归属并双构建。dev184 wheel SHA 221b00787be2f964562a61cc80f57c7175ed99cd22c99493d2b39742e8e04f53，.codex-tmp/r1-qsa-20261221-184 有离库升级、回退、163 项本机测试。单命令组合窗 qprod184c 的活动以 queue-state.json 和守卫为准。保留 21 统一重启策略，不授权重启。11、18 随 9、21、20 做同协调器扩展检查。

### 12 月 21 日 15:29 · 组合验证

qprod184c 已在 15:19:10 收窗，卡 2、5 健康，无进程，端口和测试容器释放，未停 ATK。原件 .codex-tmp/dcat-blue-1215-service-qprod184c/evidence.tar.gz，SHA256 90ff513632889ccddf7f190875ece1c5f85ae8eb90bfd71784755046e2de7028。主审查 qprod184c-frozen-review.json SHA256 3964777688f9e67a8aa688169ed512f89e07e91873e98df705fbdc8030f71550。验收工具用 59f77e18e 隔离重放，校准现场 combined_trial、visual_cases 两文件。首次复核与其仅有 visual_cases 审查器指纹差异，保留原报告。dcat 7802、蓝区 registry 6427 有效行，同代两路各秩均持续消费，细节保留达上限仍有增量，两个首波对照输出相符，清理审计通过。40 层融合 W2 仍缺浮点源观察，未记全覆盖，未签四卡或现场 ELF。

dev185 产品 53095754a，验收 59f77e18e，wheel deab381c4e119eb0ad74f2d6af7092366f74859f013cffacc4bfe67b81ccdb0a，离库回归 222 项通过。dev186 产品 93b014e66，离库 wheel 2626748332b83ad7c85652a9b84ef1e17b92cee6a3dc5f1616fceceba78bc672。先核无任务名启动后临时路径单实例切换，未开下一窗。21 全量统一 RESTART_REQUIRED，仅在绑定、许可、读回、双侧停写和重启授权齐备时推进设备验证。18 同协调器 CPU 复用。

2026-12-21 15:49 北京时间　qprod186b，124 /home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod186b，控制器 1568606，15:38:37 开始，16:38:37 截止。dev186 产品 93b014e66，验收 5ff4f21b5，输入 SHA256 4f17e7b7276277ddd82679c21d410095bf5a1c193d59a069338014c68ac47740。未设置任务名，首个 dcat saturation 查询 312 有效 token。先查 queue-state.json、bounded.jsonl 和 device/state.json，已有控制器仅监看，结束核实 release、审计、卡、端口与归档，不重发。开发树计划绑定及持久恢复差异不回填本窗。恢复核查优先于新窗，禁止自动续跑。

2026-12-21 16:02　qprod186b 已释放，守卫结束于 15:58:00，未停止 ATK。15:58:03 复查卡 2、5 均 OK、无计算进程，服务、守卫、端口已释放，/home 余 67 GiB。原件 .codex-tmp/dcat-blue-1215-service-qprod186b/evidence.tar.gz SHA256 509705e37180b7d95e8b74baddadb3b34356b88f18854e51612ccf7107cbb1dd。本目录 qprod186b-review.json SHA256 22149a99a3a74077a572e85cfad878956d14cbae62b4108447b22ae1d57b5a8a，用 dev186 离库安装包和 893d7e0db 验收侧复核。蓝区 DP2×TP1/EP2 同实例 1–6 代，9、20、11 各 dcat 和蓝区 registry 两周期，分别每入口 1144、504、1144 有效位置。六次清理审计及留存对照均相符。仅 20 在该部署通过双入口范围检查。9/11 的可见生产者两路均有实读，融合 W2 仍缺浮点源，不签全部位置、黄区四卡或现场 ELF。
下一项为 2/21 共用持久修改策略、18 真实路径和三项新导出独立核查。仅离线，未获整服重启和黄区操作授权，不续开同类窗口。第 26/28 行历史输出归因仍暂缓。

2026-12-21 16:19　dev187 产品 c32439966，构建验收 e2662003b，独立组合审查 eaf3eac1a，单项验收工具 e71db9724。制品目录 .codex-tmp/r1-qsa-20261221-187，wheel SHA256 9b56504427f8237901ec04f04aee0c3c47cd57634642672ae11da8fccd1b23b5，安装实现 79c6e44f3fbe6e60863c09ec540f6cf2823f0fd9127f56694083676fcc5e497f。离库主回归 301，组合审查 24，文本专题 35，各自通过，组间含交集。原件摘要见 queue-state.json 的 handoff.dev187.installed_reviews。ordering-first.json 保留第 21→2 行反序误拒与被遮蔽的缺属主原因。开发修复不改 dev187。
qprod187t 输入 9d7f116bd50a7a215d244b1512ef1792c4e5245af37cf16a6e64ef4a3aaa4afc，124 的 /home/dcat-q38-full-20261201/dcat-blue-1215-service-qprod187t 已完成无设备预检。16:17:49 复核卡 2 被 shv58_kv_0254_patched 的 PID 1844529 占用，启动前退出，未有守卫、服务、注入或隔离。核实时以最新队列为准。保留原输入，不重复预检或自动续窗。

2026-12-21 16:28　qprod187t 的唯一守卫 PID 1864715 从 16:20:30 至 16:25:21，原开窗上限 3600 秒。原始日志止于 DEVICES_NOT_IDLE。未进入 device 阶段，无测试服务、停容器、注入或恢复声明。进程、端口及守卫退出已核，卡 2、5 健康。16:27:29 计算列表空，两卡仍映射非 ATK 的 shv58_kv_0254_native_csa，不可用。原件 .codex-tmp/dcat-blue-1215-service-qprod187t/blocked.tar.gz SHA256 9e414328ce5bf5a20e5e5cc5d7115651e191f962a790ab771ecc411b2d83cfa7，双端摘要与内部文件已核。旧窗不重发，不自动续跑。须重新核两卡真实空闲、映射、手工窗口条件，沿用已封存定点第 18 行，不重复旧 5 项。
dev188 产品 b7fe58597，验收构建 018a37a5c，额外审查 9b2f9eb75，wheel 00f17c5b634d88ee9596de9ff0003b80611b9cd2eb59f7eeaf894a3ec2fa5aac。离库 101 项持久与组合回归、26 项导出审查通过。combined-dev188-review.json SHA256 e60d78fec88abd52e21868369ea3d4c3475c5649adeefb2ba22f3ba1b1001902。第 2、21 行权限与整服恢复未开放。dev188 离线混项反例显示具名 clean 可将不符合同一回执配方的 active_key 传回控制器，未执行真实清理。下一步在独立产品提交中收紧双入口，验证合法清理、跨代和停写隔离。

2026-12-21 16:56　qprod187u 已退窗。16:47:13 核实 124 卡 2/5 正常空闲，原控制器退出、隔离已撤、端口释放，/home 余 67 GiB。不可据此假定下次空闲。队列 current_window=null，无续窗。原件 .codex-tmp/dcat-blue-1215-service-qprod187u/evidence.tar.gz，[审查](qprod187u-review.json) SHA256 67611318645acd013ffec3ffacc80f0cf88d9a93ba29be6a583ede735bfdefe6。首错、空步复核与恢复输出差异见 decisions.md。最后上卡 dev187，最新离线 dev189 轮包 6798ea9d0831588d1b52c1ab8e84b615a698973d26f2a328b3f6aa95106afbea。接续同一计划的来源提示、持久库存取证、文本角色展开及真实分派分级。不能把本次上卡或只读回放计作后续产品、全层或黄区验证。

2026-12-21 17:03　dev190 产品 f731a624a，验收 8059692d5 与只读补验 cd5810411。双构建 wheel 33d41a04af469783dd15e36a227767802c3b0554b3a264eabb89f2eab04616d9。原件在 .codex-tmp/r1-qsa-20261221-190。隔离安装 55+70 项通过，旧目录历史测试单列 9 项，最终只读校验器 17 项复验与前组重叠。旧包保留。下一步按配置展开角色与多层候选，核第 18 行同一会话与逐层读者，再复用到其他文本和缓存。无活动窗，实机仍为 dev187 第 3 层，联合持久项仅启动核验，未授权重启或黄区操作。

2026-12-21 17:16　dev191 产品 92de068dbd306c006d8e49b93490d313f22a112d，验收 3bec50f5d，wheel 319dc1cd508bc3dfb9bf61b12d859f0154014a81161bd47e0a8da6f296c0e790。双构建、干净安装升级回退、默认与显式选择器 3/1 项及离库 55+76 项通过。原件 .codex-tmp/r1-qsa-20261221-191，校验值见 handoff.dev191。多点恢复及有效行仅 CPU 回放。当前无窗，实机仍为 qprod187u。下一个改动是 14/40/41 的同代多层主缓存，随后 15 的 GDN 延迟加载。2/21 组合只读。保持自动续窗关闭。

2026-12-21 17:24　dev192 产品 7302b696df0a63bea5dba42f8182e18f29b91455，验收 035e18555，wheel 11972b2c410be13728b517f616dcc2768ddcf27c16d8ad9e2a6d11dc0cb685a7，原件 .codex-tmp/r1-qsa-20261221-192。双构建、离库安装升级回退、3/1 导出与 55+97 项通过。无新窗，qprod187u 仍为最后实机。接续 15 的 GDN 多层库存，保留未加载时拒绝并在无注入解码后核实际入口。

2026-12-21 17:45　dev193 产品 31ac04b8cce7a7ed8fb93585d5015a2b2c3d8b8c，验收 7c8dbdfd805db445617a3c343145b3469829e53f。wheel b6f80c5663e6aa125da2b83e7695688b6e2b45522b639dce297b5308c4e182cb，安装摘要 cc5fdf6e76400ddc130fc6994deadd7a282d824135b3bb7a0af05333c4d255cb。原件 .codex-tmp/r1-qsa-20261221-193，双构建、离库升级回退、3/1 导出、55+113 回归通过。role-links 含 9 个变体的 48 个函数，slab-layout 和 slab-tp1 为参考源码离线回放。保持 qprod187u 为最后已释放实机窗。下一项第 3 行共享专家实际 TP 切行与多层激活，另核第 7 行 MLP 首读、7/13 路由的实际分派。2/21 联合只读，黄区、重启、发布均未执行。

2026-12-21 18:01　dev194 产品 c3b5269c204f661fd8bcb1f0cc4219b35486631d，验收 91b867f4345e6cca9fa5c846482c693374670efa。wheel 9a93d502390404e191b21391600a0a878f0f55773bb1cc083eb2069461413c47，安装摘要 efa129a79e25dd32780c9c5ac915b8e15efe6992a8a703e1b1d5d1b5b099e9ee。原件 .codex-tmp/r1-qsa-20261221-194，双构建、离库安装与回退、3/1 导出、55+134 项回归通过。role-links 含 12 个变体 71 个函数。末窗仍 qprod187u，未新增实机。下一项在现有 AllGather 适配中核第 7 行专家超额、第 13 行多层的源、实际槽、真实回传与按层审查，避免把旧层 0 回放当整轴证据。

2026-12-21 18:16　dev195 产品 83a1df7c39404f83245f375b99638444efb18df7，验收 87744673ce24a33dae76a09f6bcd7cf517b784f3。wheel 802ba50829c7a9c9b7e7450bced636f042083a4e1f64673dcd576558336bf3ee，安装摘要 8687630ad62a4762bd5f33807f83f12eaf4afdf208fde126e7ab3c714cdce6dd。原件 .codex-tmp/r1-qsa-20261221-195，双构建、离库安装回退、3/1 导出及 55+134+93 项 CPU 回归通过。role-links 14 变体、84 函数。末窗仍为 qprod187u，无续窗。下一步修正 12/19/23/24/39 末行映射、24 实收读回与版本指纹，其后 26/28、38。历史恢复输出差异不重查。

2026-12-21 18:23　dev196 产品 b59bb932af4a8d9c0e1bf44ece32ea5cd75e4362，验收 77bc9bfc608df2c50e643df6efd890c42774fbf3。wheel f79156a7847d7cbbde2d0cf446d8fc84a612c7d7dea6e0837a1b38e0b70d2003。原件 .codex-tmp/r1-qsa-20261221-196，双构建、离库安装回退、3/1 导出、55+135+42 项通过。role-links 18 变体、98 函数，reader-abi 为四个参考归档的签名核查。下一项 26/28 有序逐层写域、共享回调和 HC/门控首读，继而 38。没有设备窗，末窗仍 qprod187u。

2026-12-21 18:32　dev197 产品 3ae0d585d7be03c4762824e93484b7a5ac7ba1fd，验收 04c21239cb74565eb5aa2ad6e67b55f7d7c924cf。wheel 971a9fbe16c4a5135eff90c239f6cf42849c7d7699f368bb84eaf0e5694508be。原件 .codex-tmp/r1-qsa-20261221-197，双构建、离库安装回退、3/1 导出、55+137+39 及独立历史 9 项通过。role-links 20 变体、117 函数。末窗 qprod187u，无续窗。正在处理 38 有序 TP 分层、共享监视器和明细耗尽。

2026-12-21 18:42　dev198 产品 b629b6c321f645e3167a5c72485ddb26ec15a37c，验收 dd2d9f3fe8cad3e6cad3d8ffcadbd7350e8a9290，wheel e4a75a1b64bc47d61ca000b87c23fbe4dcfa88ae6c7369faaf17cba4dd4f318f。原件 .codex-tmp/r1-qsa-20261221-198，双构建、离库安装回退、3/1 导出及 55+141+21 项通过，21 变体 140 个函数。末窗 qprod187u，无新窗。下一项按 §4.4 用现有投影 JSON 生成预期角色，核混合与全融合、跨成员一致及 V4.1 五类 CPU 对照。

2026-12-21 19:07　dev199 产品 bdd54851460ba19dda20d2200d2cf49f4be38d15，验收 c48dda8d847213342b970a4f1ea2dc1c92a6dc2c，0.5.0.dev2026122120 wheel e3a71697f46445f73025b3dfeef54acbb1efe13287bc423f7c5eaae1ed049e4f。原件 .codex-tmp/r1-qsa-20261221-199，双构建、离库安装回退、默认三命令和历史单命令、345 项 CPU、21 变体 140 函数。四成员 Qwen4 分离和局部排除后组合、V4.1 16 成员结构、第三合成模型回放均不签现场。末窗 qprod187u 已释放，队列无窗、无续窗。接续融合 QSA 单个生产事件及真实联合读者、主片与复制索引的逻辑归属。保留 2/21 只读和旧 W2 缺口。

2026-12-21 19:23　dev200 产品 440dc3ea0561aebf537e21a69bd6a16f59e78881，验收 4331c2bb18a190310e27d4a08a0620dd617816f8。0.5.0.dev2026122121 wheel 3f8e572eee323abcb7da9dbd8992a3f9ebad3a57053e3f68ab94c9563bc5c741，安装摘要 cad3ce57beaecf8450adc00671d2bbefae3843f4904f7ec8a609c7601bfccb27。原件 .codex-tmp/r1-qsa-20261221-200，双构建、安装回退、三项与单项导出、离库 63+141+156 项通过，joint-modes.json 记录四成员同实例切换。第 9/11 行按可验证的合并读者登记，20 仍按独立借用能力限定。保持 qprod187u 已释放，无新设备窗。下一项从绑定清单合并物理写者并保留每个逻辑读者，复验 Qwen4、V4.1 和合成第三模型。

2026-12-21 19:49　dev201 产品 da3c6919799bd3378ee0daca3a97b907001641f5，构建工具 30dbcbd17efe883f39645944b6f316fa61a9a750，补验至 2545f1ce36140a4da449d1bd670194f78982acba。0.5.0.dev2026122122 wheel 9688894b19a5b83b89cac73bb0dce572733ec0088e62a723152bb102034ce386。原件 .codex-tmp/r1-qsa-20261221-201，离库 604 次测试，扣除两个文件的复跑共 590 项。真实运行仍停在已释放的 qprod187u。接续单模型 JSON 独立只读入口及同 wheel 对照，控制与恢复绑定本代计划。2/21 联合只读，无新窗、重启或发布。

2026-12-21 20:11　dev202 产品 ad912d516a6f0c77b9f446c83cd942123c957f3d，构建工具 023c9fbb47a0127399b322309ec2ace014fa719e，客户端 f1fdad78a4166a70e11a304e2ef6e504ff830e3c，补验 85eac2459679ff213002dbccf7f25477d49814bc。0.5.0.dev2026122123 wheel 4275520a0704159baecd4ed61cadec35a29ad8b128b75c6891d1425c36307343。原件 .codex-tmp/r1-qsa-20261221-202，[核对索引](model-preflight-dev202.json)。两次干净构建、安装升级和回退、单次安装切换两份清单、445 项不同离库 CPU 测试通过。只选用 paired-accept-review.pyz，旧 paired-accept.pyz 保留缺 Torch 首错。Q4 四成员和 V4.1 十六成员的真实元数据对照、第三结构单分支和共享分支均限离线。下一项在同代只读清单上接续非投影角色和现有部署分派，保留实际消费、全组授权及恢复硬条件。旧包回放不换清单。qprod187u 已释放，无新窗、自动续窗或现场发布。

12 月 21 日 dev204 接在 dev202 之后。以队列和 qprod204x 实际回执为准。蓝区选用外置 Q4 清单，未设历史任务名，单 API、DP2×TP1/EP2，第 9→18→20→11 行各 dcat 和注册表独立验证。保留启动清单与期望摘要至退窗，不热切换。黄区 .84 单 API、DP2×TP2/EP4 另核全员、两组消费、真实业务中间件和 ELF，未获现场操作或发布授权。

12 月 21 日晚仅限 124 A2 卡 2、5 的 Qwen4 专用测试实例。从 21:13 起至 12 月 22 日北京时间 08:30 止，允许健康验收通过、原窗退净后，按 §2.3 手动串行接下一合规窗口。沿用较短的 3600 秒守卫，另留退窗核验时间。每窗重新核授权、身份、健康、映射、端口、空间和独占。不得绕过单项许可或自动重试，冲突、异常、恢复失败、身份不明即停设备链并留证。全局自动续窗保持关闭，到期本例外失效。不授权重启、复位、停其他业务、持久写入扩围、黄区操作或发布。

本地候选位于外层 outputs/01a24e14-8d23-7570-8fea-765708735e5e/q4-declared-dev204-review/Qwen4-dev204-model1.zip，SHA256 21ef7120835a2bf50a49b862ee4ff160630e2dd3ae2715288f463fcaff612602。wheel 2ff38c0de4fbd275d959a106d70608ae4aff5b8f0e6b21ac1d5f8048a28602b2，q4.model.json d4ae4a8f670ae5057b3ebd4f3084a4a9e2a25799954cf6e4651232e8433b4980，配套四卡客户端 1b428f811fce84c1537dddf3575b7d431ad42f0574cac0bcebc3aa7deeb17501。四项 8 轮与实测索引独立，不回写封包。新候选依序接 10/31/37、6/22/30、14/15/40、7/13、41 和 5a–5c。涉及 TP 汇聚的证据限真实多成员组。未开放项目按各自原因保留。
