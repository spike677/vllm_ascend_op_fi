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
