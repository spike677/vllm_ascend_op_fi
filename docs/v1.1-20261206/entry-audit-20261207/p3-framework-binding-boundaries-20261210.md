# 框架事实绑定：生命周期与消费边界

本说明是 P3 后续实现依据，不修改正在验证的 r6b。对应安装源码、函数位置和 SHA 见 `p3-binding-boundary-source-review-20261210.json`；读取规则总表见 `p3-framework-facts-reading-rules-20261210.md`。

## 绑定时机

| 阶段 | 已确认的框架行为 | 后续绑定要求 |
|---|---|---|
| 模型加载完成 | 两镜像 Ascend Worker 的 `load_model` 调用实际 runner 的加载方法。原 V1 方法结束前还可能包 ACLGraphWrapper；新版 V2 调用基类并设置 model_state。 | 在完整加载方法返回后读真正计算层，不能在内部 loader 刚返回、包装和补丁尚未完成时固定对象。记录实际类/MRO、父模块、参数用途、quant_method 和活动 callable。 |
| cache 初始化完成 | 原 V1 `initialize_kv_cache` 会建立后端、cache 张量和共享层；新版 V2 会先走上游分配，再设置复用布局、递归状态拷贝等运行对象。 | 在完整初始化返回后补齐绑定好的 cache 视图和实际组配置。不得提前以 shape 代替 cache；重新初始化时整代更新，旧视图不得继承。 |
| 编译/预热开始前 | 两镜像 `compile_or_warm_up_model` 都先执行预热，再按配置进入 `capture_model`。 | 在进入这一步之前确认模块绑定与 cache 绑定属于同一加载代。图模式在 capture 前安装边界；不能等服务已就绪再补图内 hook。当前 P3 使用 eager，不据此宣称图模式已验证。 |
| 实际执行步 | context 提供本层真实 metadata；普通 attention 的 slot mapping 与 GDN 状态索引是不同数据。 | 每步直接读框架实参，不跨步缓存映射。无 metadata 的 profile/dummy 阶段不记成真实消费者；不注入，也不形成通过证据。 |

现有 B3 runtime 是首次 RPC 时延迟创建。后续实例事实绑定必须接入上述加载和 cache 生命周期，不能只在延迟创建处新增一次属性读取，就声称满足“图捕获之前”。所读事实与试注入结果分栏保存：事实不降格为候选，消费者和恢复仍需实际验证。

## 两个已定位的不透明消费边界

`qwen_gdn_attention_core` 根据 `layer_name` 从 `forward_context.no_compile_layers` 取得实际对象。`use_aiter=False` 时，前三个张量是读入的 qkv、b、a，第四个是被写入的输出。`use_aiter=True` 时第三个变成输出缓冲。因此不能把 schema 的所有张量都算作读者，也不能仅凭参数的 mutates 标注推断标准分支是否读取 a。后续组件按实际分支和绑定层确认读入对象；成功调用后才记录消费，调用失败不补造凭据。

`triton_split_qkv_rmsnorm_mrope` 读取 qkv、norm 权重、cos/sin 等，创建并返回结果；新镜像还增加 positions、weight_offset，并另有写入 gate_output 的变体。适配应按安装版本确认参数含义，绑定实际活动函数。一次 qkv 改动只选择此入口或它的上游入口之一，不叠加注入。

这些源码说明解释了 w18 的列投影角色为什么尚未通过消费者审查，不能据此将那次拒绝改成通过。视觉 merger 在文本请求中未命中，也需保持单独的部署/请求范围记录。
