# C3 prefix-cache 实机前检查

两镜像已归档 AsyncLLM 源码均支持 reset_prefix_cache(reset_running_requests=False, reset_connector=True)，且返回布尔值。两个 OpenAI CLI 均支持 enable_prompt_tokens_details，业务 API 返回实际 num_cached_tokens。

不改当前产品候选。026、新镜像分别开显式 prefix-cache 窗口，代表项为 weight.requant_bias、norm.output_gain、logits.random；同一候选已完成1139项CPU和双镜像安装检查。

工具先用同一条长提示串行发两次无注入业务请求，第二次必须出现 cached_tokens>0；再按现有角色试验执行注入、真实读取、效果、clean和恢复。验证请求前由宿主排空并冷重置缓存，clean后收齐全部Worker的原位状态重置证据。最后重复最初的业务提示，cached_tokens必须为0。独立审查重新读取API原件和全部Worker审计，不相信工具汇总字段。

预检查未能观察到缓存复用时，停止该窗口且保留原件，不据此声称prefix功能完成。缺Worker、reset返回未知、旧快照写回、未清缓存均失败。CPU模拟覆盖4个非连续rank。KV prefix复用的每请求租约仍不开放，本次不扩权。

工具6项CPU通过。工具变更只加入可见缓存统计和3条独立业务请求，不改变机制参数、恢复标准或冻结预测。
