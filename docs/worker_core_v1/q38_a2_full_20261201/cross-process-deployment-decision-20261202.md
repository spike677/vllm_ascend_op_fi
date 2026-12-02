# 跨进程代表项按实际部署身份补足

负责人决定：按“类别＋部署身份”补足，保持登记门禁。原 16 个类别代表项只是起始清单，不能固定为最终数量。

已有真实证据：共享服务 18、22 的 deployment_sha256 均为 a1f4295d6dc73ac6cb00cf7c18a81c7752d3c0f7b6dab9479eec0057204e21de，持久区 21 则为 713ba1388ef60c4a22dcf9f03e2f43117f7871946f6425559d82b0c49c23f41e。同一个服务、同一个 profile 也不能假设身份相同。文本和视觉两种 profile 的 A.precision 更不能互借部署资格。

执行：第一轮 49 项使用冻结后的同一源码。取得各项真实 deployment_sha256 后，由 profile_plan.cross_process_groups 按 class_id 与该摘要生成分组，每组选择一个代表项。每组回传两个不同 Worker 启动身份的原件，由现有 consistency_gate 重新计算。最终数量以此汇总，不手工填写。

新进程仍配置完整 profile，仅通过 --run-only 筛选执行项，避免配置清单变化导致公共会话摘要漂移。cross_text/vision/communication 不传基于实际分组的显式选择就拒绝；不能默认沿用旧16项列表。尚未取得49项最终原件，因此当前 final_count 与 final_groups 为 null。

登记工具 consistency_gate.py 没有修改：仍要求类别一致、implementation_sha256 与 deployment_sha256 精确相同，且确有新进程、完整指纹和恢复证明。源代码快照不同、部署身份不同、缺项或重复项均不能用来补足资格。
