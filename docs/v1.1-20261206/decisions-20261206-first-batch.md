# 第一批执行决定

负责人附件 6a864ac7 已确认 b988b14c 计划及第9节五项默认值。现在执行 V01→V02→V03→V04；第二批保持静态草稿，第三批 WAIT_EVIDENCE。V05及V09–V23仍依计划后续排期，未混入当前候选。

卡顺序为①库行1/8配置实验，②c22冻结包的65公开名/67内部配方验收登记，③v1.1候选。每窗最长7200秒，/home≥10GiB，gyl_test仅挂卡而无实际句柄时保留，有实际占用则退出本任务窗口。结束撤销隔离、归档原件。没有新标签，不改LATEST。

17:25（北京时间）启动 configuration-20261206/w01。复用w24的16条8K原请求；原模型config只读。实际0.26配置字段为 text_config.rope_parameters，故通过 --hf-overrides 给配置副本设置 YaRN factor=4、original_max_position_embeddings=4096，保留M-RoPE字段；不是无效的顶层rope_scaling。基线→故障→原配置重启→PCP2→DCP2→原配置重启。各次使用普通vLLM业务入口，无故障hook；启动失败也保存完整拒绝原件。

V01：将11个c22固定源码SHA合同集中到StackAdapter。各调用点原错误码、CPU模拟边界和动态schema/ABI/dtype/布局守卫保留；源码漂移不自动接纳。首轮原159项与新增7项CPU通过。当前不是V01完成声明；逐点对照、无设备及A2仍待完成。

历史plan-review.json/source-review.json对应b988b14c的文档审查，保留原件；产品开发的状态和验证以本目录execution-state及新receipt为准，不覆盖旧报告冒充新审查。

2026-12-06T17:49:12.194356+08:00：①已闭环。归档SHA 9bcad5c702258dc85a887a58d98802dffce8ea8a41d61885cf19a384028cf488。②使用原c22安装包，首批8项，验收工具按题拆为8个完整owner循环以避免8192事件容量溢出；完整16条请求保留，不把每题无回答变化当作整体无效果，恢复/覆盖/消费逐轮审查。V01–V03 CPU179、安装目录独立无设备179均通过，A2仍待②。

## 7-token 原文与三路径调整（2026-12-06）

档案 SHA cbea08f16c4b18e9594ba1814c5e8d2393225cf360a735da4b1050f46023d890 校验通过。公开 0.30 源码证实 prepare 后才有本地行身份；MC2/FUSED_MC2 用返回 mask，ALLTOALL 没有 mc2_mask，按实际 split/request join 排除 padding。纯 CPU 契约与工具累计 226 项通过，不开放 V4 注入。具体源码纠正和黄区下一窗口执行单见 v4-post-prepare-contract.md 与 v4-next-window-observation.md。

c22 继续，未修改卡上工具或产品。KV 写入后不一致不能由哈希推断成 NaN 规范化；c23 分开捕获第一份写入前与写入后原始差异字节，门禁仍严格字节相等。摸底汇总必须附这两项状态及后续时间估算。

## 摸底完成后的证据更新

c22 摸底已结束：65 项中 40 项采集并独立复核通过、25 项失败，正式登记 0；失败分为独立量化/精度/通信参考 18 项、LM-head 参考 1 项、scale 派生镜像证据 1 项、KV NaN 写入链 3 项、跨块输入范围 1 项、第 26 行 trace 1 项。逐项名单和文件范围见 c22-survey-summary.md/json，原失败记录保留。

NaN 检查现已从假设转为实际输入复放：8 份首次失败样本的 uint8 上传和 clone 保持位模式，固定 NPU 栈既有 where 链会把部分 NaN 位模式变成 0x7fff；同链复放的完整 SHA 与现场一致。修复只使独立参考遵循该计算链；不能把任意 NaN 判等，实际写入和恢复继续严格比较完整字节。LM-head 与通信的实际输入校准一并完成，共 12/12；详见 rc1.1 分支 docs/b3-rc11-20261206/actual-failure-analysis.md。

c23 候选 full-c23-r1（34f482ba，源码清单 dac257d654ad44edadddf39ec6bbc54940be4ee64676b429f3bb20d634ec2a78）CPU/无设备检查 189/189 通过，a06/a08 的 30 项日常基线、故障和恢复完整 logits 全部逐位一致。全部 65 项 L3 正在同一身份上重新执行，进度以 execution-state.json 为准；通过后才生成登记、发布 rc1.1，且不切 LATEST。V4 三路径契约和现场观测单已交付文档，V4 注入仍等待现场证据，不进入 c23。

## c23 a11 两项工具问题与 a13 完整重采

产品候选 full-c23-r1 不变，源码清单 dac257d654ad44edadddf39ec6bbc54940be4ee64676b429f3bb20d634ec2a78。

- matmul.accumulation_range：统一实例含视觉塔，show 为每 rank 231 个目标，纯文本仅执行 176 个语言目标，55 个 visual 目标未运行。原 q0 的 applied=consumed=restored=2112，failed=0，标准 clean 和双 rank 审计通过。失败不计资格。a13 改用原 SHA 的图片及原 8 题 4/8 token，完整覆盖 231 目标，不排除目标、不改产品。
- kv.misdirect.cross_block：q2 非有限值回包缺 usage，工具误报长请求未跨阈值。同题基线实际为 4670 token；同请求双 rank KV 原件 page=[7,6,5,1]、block=1536、source_slot=1597..1600，证明逻辑位置 4669..4672。每 rank applied=consumed=restored=256、failed=0；审计归零。工具仅对已经证明归因的非有限值回包使用“配对实际 usage + 同请求 KV 页位置”复核长度，未知来源/错题/缺 rank/未恢复仍拒绝。a13 完整重跑原 8 题 4/8 token，不把 q0/q1 或失败 q2 拼作通过。
- a11 保留两份失败和继续决定，剩余项照常运行。卡序 a11 → a12 → a13。独立审查 r4 保留两项未登记状态；最终合并必须有 a13 同候选的完整新记录，仍须精确覆盖 65 个公开名、67 内部配方。
- c22→c23 日常 30/30 逐位对照、产品 CPU 189 项和源码身份不因工具变动失效。最终发行附七份原件档案 a06/a08/a09/a10/a11/a12/a13。正式登记和 rc1.1 发布须等最后复核通过；LATEST 不切换。

## c23-r2 收尾与新增日常路径缺口

65项均已有结果：64项完整通过封存后的独立审查，matmul.accumulation_range 在首个视觉循环被拒，正式登记0。a18其余14项继续完成后正常收尾，双rank审计归零，本任务容器退出码0、控制器退出、端口关闭，隔离撤销；8,839份原件文件校验通过。详见 c23-r2-close-summary.md/json。

失败原因已用安装包CPU复现：W8A8框架的q/scale在QMM前做squeeze(1)，现有精确形状检查误拒同存储视图。c22和r2的该守卫相同。最小修复只拟作用于accumulation_range，不改其他handler，补丁尚未应用；因为会触及日常路径，超出此前“只修验收证据”的范围，已向负责人请求明确批准。当前111份候选文件仍与r2清单一致，不打标签、不切LATEST。若纳入新身份，按既定规则重跑65项L3，不能迁移r2资格。

V4 7-token SHA核查、三路径post-prepare契约及7/8-token观测单均已完成；NaN的8份真实样本定性和严格字节修正已完成。V01–V04 CPU与无设备235项结果保留，实机仍排在c23闭环之后。
