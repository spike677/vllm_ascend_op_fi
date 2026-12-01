# Qwen3.8 A2 完整版 v1：历史开发检查点

本页保留前一开发波次的原始状态和隔离时间。当前进度以同目录 `task-audit-20261202.md` 及其逐份审查记录为准。

**尚未完成最终v1：P4未冻结，正式L3记录为0，P5未打包。所有下列通过项仅为开发波次证据。**

分支：`codex/blue-q38-a2-full-20261201`。已推送检查点`c9973f80`；只推分支，不合入main，不改历史发行标签。只使用黄区文字规格，不使用黄区实现代码。

## 阶段状态

|阶段|状态|
|---|---|
|P0|41行规格矩阵与输入文件SHA已整理；6项局部语义/协议问题见issues-and-plan.md|
|P1|集成r1/r2.1/31/公共运行时；18冒烟完成；38正例及缺rank负例开发证据均通过，分别保留各自快照SHA|
|P2|9个registry子命令、L0–L3、两份cfe、session、Python dcat兼容层和真实Unix socket CPU测试已实现；参数透传和会话摘要语义未决，因此完整实机用户路径未通过|
|P3|下表开发波次通过；第2行两档、模块输入整批补证均通过；语义未决项关闭|
|P4|49个命名条目展开到p4-regression-plan.json；未冻结，不借历史身份授予资格|
|P5|最终ZIP、安装检查、L3与用户效果表未交付|

## 已通过开发审查

组合：A2 / Qwen3.8社区W8A8 / vLLM 0.26 / CANN 9.1 / TP2，卡2/5。

|机制|独立审查|源码清单SHA|
|---|---|---|
|9 saturation / 37 trunc|`quant-proof-review.json`|`91cbba06c0dace0174fb7aff676a42ccba7cc28758cf7db8883dbb700df323b4`|
|16 Conv FP16|`vision-proof-review.json`|`91cbba06c0dace0174fb7aff676a42ccba7cc28758cf7db8883dbb700df323b4`|
|32 internal recompute / 17 output gain|`visual-more-proof-review.json`|`fda726d8970136361b6df9c2582ea3a393116d77c2c2fb6d46027b14c0be742c`|
|7 MLP output / 19 reverse split-K|`outputs-proof-review.json`|`ff6a38944e71055f8c1d1d08fe3bf12096dc7a41edc241c006899554b429ee4d`|
|24 sampler exponential noise|`sampling-proof-review.json`|`9062ad32d335af2fb740f5db53d93109aefb0594c1bdb05f907f151cd0541aae`|
|21 scale +0.001|`persistent21-proof-review-r2.json`|`8f128fd7747f5eec05061567dfd38ddf47988ac3931fc4f5d45e0cabcb43e6f5`|
|12 LM-head rows 10/11/12|`persistent12-proof-review.json`|`8f128fd7747f5eec05061567dfd38ddf47988ac3931fc4f5d45e0cabcb43e6f5`|
|20 Conv precision四档|`conv20-proof-review.json`|`3d211395bd302e4c5f0aab2b5fb3587da3d77d9773747ba2bc17f2bb4f82ab39`|

|2 weight faulty_requant / param_perturb|`persistent2-requant-proof-review.json`、`persistent2-xor-proof-review.json`|`d9fdaf4c2188ea7f8a34b933d495873f9f131cd5fd27f76b1c1484ed51fd8dcd`|

|7 module input / 19 reverse split-K重跑|`module-proof-review.json`|`d9fdaf4c2188ea7f8a34b933d495873f9f131cd5fd27f76b1c1484ed51fd8dcd`|

各审查均检查同组Worker两个owner、逐rank真实消费者、区域恢复、全量hidden/logits的OFF/health精确恢复和资源归零。具体计数及效果见审查JSON，原始回执保存在对应证据目录与124原始运行目录。开发验收工厂不是正式登记。

- 第19行每owner/rank applied=4、changed=1，不把相同值写入算失败；目标token补充观测后有最终概率变化。
- 第12行rank0拥有目标词表行，rank1无目标行但有真实head/sampler调用，明确记守卫；不能把rank1伪造成写入。L3工具额外核对词表分片、目标token、census SHA和跨owner一致性。
- 第21行原审查器混淆组owner与provider内部nonce，修正为ticket→worker→generation→nonce链后审查通过；原失败审查保留。
- Conv20四档每owner/rank一次真实encoder Conv调用，后续decode不虚构视觉调用；操作数变化和输出变化分开报告，failed=0，整批472.16秒。

## 未通过与修复

- 第2行首轮prepare拒绝：实际QMM权重参数是x2，适配器及CPU夹具错写为weight，尚未写入。已修正并增加加载模型前schema核查、旧参数标签拒绝测试；同因修复第1次后两档均已通过开发审查。失败原件`persistent2-first-review.json`不改。
- 第2行实际权重NZ格式29，逻辑245760字节、物理327680字节。新增只读ACL全物理存储见证，包含padding及辅助scale对象；写入/恢复仍走已有租约。任何字节不一致均拒绝资格。
- 模块input_gain及19整批重跑已通过，见module-proof-review.json；原失败原件保留。
- Conv20首次未通过是公共attach遗漏视觉校验分支；最小路由修正后上表四档重跑通过。
- 其余未决项详见issues-and-plan.md，不暗改机制语义或会话协议。

## CPU与隔离记录

- CPU集成312项：310通过、2项既有研究入口带理由跳过，见cpu-1796148227894226700.json。之后x2接线修正的7项针对性CPU测试全通过，见cpu-1796148383850961800.json。不同代码快照的结果不混称最终门禁。
- 已结束窗口的isolation_removed均为true。21/12窗口见persistent21-12-run-summary.json；Conv20/第2行首轮见conv20-persistent2-first-run-summary.json，18:03:39 UTC解除隔离，没有停止外部容器。
- 第2行窗口于18:15:41 UTC解除隔离，无外部停止记录，见persistent2-proof-run-summary.json。后续缺rank负例/模块输入窗口于18:25:28 UTC解除隔离，无外部停止记录，见missing-rank-module-run-summary.json。

最终源码身份、运行时身份、工厂身份与原件SHA分别保留；P4必须按冻结后的统一身份重新回归，不拼接开发波次冒充最终结果。

第2行两档各同组Worker两个owner，每rank一次持久写、4次真实QMM读取，failed=0。加1饱和档changed_elements为245734/245737；xor档两rank均245760。物理主体327680字节、辅助对象96/96/192字节均按原SHA恢复，每rank预留1312256字节。NPU耗时319.68秒、310.85秒。

第38行缺rank负例耗时121.08秒：实际HCCL暖机成功后，rank1不进入目标通信，rank0实际进入后非零退出，所有子进程回收。p1-38-review-with-negative.json明确两份证据是不同快照，只作开发补证，不能授予最终身份资格。

模块整批381.37秒：input_gain每owner/rank1216次实际命中，changed_elements2432，failed0；reverse split-K每rank4次、changed1，failed0。input_gain耗时倍数13.32–13.43，只记录、不作门禁。

Git字节核对：6个文件曾因换行规范化使工作区与Git blob不同。已将实测字节保留规则写入仓库.gitattributes，差异仅换行；702个源码文件逐字节核对见git-byte-audit.json，不能依赖仅本机info/attributes。

目前不再占用卡2/5。下一步需要先收敛issues-and-plan.md的6项决定，再冻结最终身份跑P4；否则P2协议变更会使此前最终回归身份失效。P4/P5仍未完成，不把开发结果交作完整v1。
