# 独立 profile 与 8K 工具修正

产品身份保持 `57943a09c8773838b1e39b34f2e13cc32ece371229b3c6e03972d77d11ce43fd`。本次只改 tools、实验工具和 CPU 测试，没有修改 dcatpfi_tools、运行时、机制或部署参数。

## 文本窗口

36 项独立启动于 `/home/dcat-q38-full-20261201/p1-1796204868069529862`，源码清单 `a731686b0eace9949b891eedcea8176e74ed1267d1c444e0755a985332628e0f`，工具清单 `d3c1cbe6513ec08ef2714ed130bd7426b62cb78e3a1ab42914f8142fbe7a747b`。启动记录 p1-launch-1796204835011632700.json。结果以窗口收尾后拉回的原件为准，启动不代表通过。

失败项保留原始异常。只有两 rank 的 lease/owner/binding/wrapper 均为 0、金丝雀完整 hidden/logits 精确一致、该服务全部刺激集合的基线检查精确一致，才继续下一项。失败证明另存带 SHA 的原件；不复位 Runtime、不擦除活跃租约。任一检查失败立即退出窗口，控制器 finally 撤销隔离。后续仅使用 --run-only 补跑失败项。

CPU：cpu-1796204817034470100.json，15/15 通过；包含资源非零、缺 rank、基线变化拒绝和安全恢复后继续的工具测试。

## 8K

旧窗口 p1-1796199770823500353 在 baseline API prompt_logprobs 评分时 OOM，342.462 秒后退出。16:28 窗口停止，后续文本未启动。原件本地保留在 evidence/rope8k-e5d7-oom/，sources.json 给出路径与 SHA。

- http-server.log：92584 字节，SHA256 `3a91055d31e66da2036bd7d7a4da3b0f197b6e1d0015f01cde84b06a72f900f9`。
- report.json：248916 字节，SHA256 `91126af848bbd19e5c6ccc54359a2a28d0f2d31beb07a9a59436a2ef4881c7ed`。

新工具仅对 external.row6_rope_clip4096 / 8192 / 4-token 实测范围禁用 baseline 和 fault 的 API prompt 评分，记录 API_PROMPT_SCORING_NOT_APPLICABLE_8K。保留 Worker 参考强制 decode 的 NLL/KL，逐项给出实际 prompt token 数推导的绝对输入位置；首个位置明确标为 prefill，后续位置为 decode，均须 >=4096。不得拿采样 logprob 替代同前缀参考强制结果。不同机制、不同上下文、非 token-ID 长请求或仍提供 API prompt_sender 都拒绝。

CPU：cpu-1796205002228748100.json，25/25 通过，覆盖 baseline/fault 均不调用 API 评分、错误范围拒绝、真实绝对位置和同前缀指标。该 8K 修正不在已经运行的文本快照内，将在独立 8K 窗口验证。若仍 OOM，停止报告，不调 gpu_memory_utilization/max_model_len。

## 汇报

窗口运行期间持续核对实际远端进程和回执，不以旧状态宣称运行。前 5 个文本机制完成后报告逐项墙钟和文本剩余估算，不以 B8 外推。不继续非请求耗时统计。各 profile、跨进程、L3/台账/dcat/P5 尚须真实完成后再登记。
