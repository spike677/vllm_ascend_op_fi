# C25 Native HCCL 实机与独立复核

- 窗口 ca55-native-hccl-w46：PASSED，784.454 秒，已停止本任务容器，无隔离。
- 累计 A2 实测故障加恢复：58/65。最后部署绑定 5/38、可开启 1/65；窗口关闭后当前无运行部署。无 L3 登记。
- 两个 rank 各 applied=consumed=12384、failed=0。inject 5.539 秒，clean 0.312 秒。16 组基线、故障、恢复完整回答及 logits 与 c22 原件逐位一致，双 rank 审计归零。
- 真实 HcclAllReduce 符号日志、原 c22 ELF、私有 ABI 探针、量化缓冲区参考、原调用方未改动、disarm 后 state/buffer=0 均已核验。
- 源码清单 SHA256：ddfa4163146422a1706b0e824bc38ce1fa75509c8de5354f9566a5fa9971b6f5
- 原件归档 SHA256：6a2f5f2fd493e2e176da461ec5ad3f08e072e59771d33794270b865c3dfc5fc2
- 原件清单 SHA256：ca205b735405aec8807b07bfcc1a06fc5fbcdec92ce9dd46c100282338437fc7
- 独立复核：ca55-native-hccl-independent-review.json，使用包内固定源码与原 baseline wheel。
- 下一项：第 26 行 C26/C27/C29/C30 观测，不修改原 Native 库、owned_copy/complete_copy 或故障数学。
