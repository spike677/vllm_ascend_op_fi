# C11 故障差异与恢复补证

ca43-alias-w33 已关闭，用时 658.596 秒。C11 绑定在 15.884 秒内完成，未扩大 RPC 超时。完整原件包含 348 个文件，归档 SHA256 为 `7e3b131319c4969fb8ec1fe82f576aa7ade521a77f6f01df177114e98edbf5dd`，原件清单 SHA256 为 `c8a8d507c224d719833515d2b2f58ae4ec709eeb68fae81f36ca40d1f130d990`。

独立复核固定 ca43 源码清单和基线 wheel，重算真实请求输出与观测页证明。16 条基线全部与 c22 一致；16 条故障结果只有 6 条逐位一致（编号 0、1、2、3、10、11），其余 10 条不一致。捕获的 8 token 故障请求在两个 rank 上各有 128 次真实私有写入、base 不回写及后继数值消费者证明。整个故障阶段每个 rank 的 16 层均 applied=consumed=95，failed=0。

标准 clean 用时 0.311 秒，双 rank restored=true，owner 空、活动 hook/lease/snapshot/native region/pending 等审计为零，recovery_required=false。测试工具在故障对照断言后执行 clean，但未继续采恢复请求。因此不能把这轮记为完整恢复通过，累计仍为 43/65。

该故障消费自然分配的、未回写的 base；新增取证可能改变分配复用，但这只是待证假设。没有 c22 同步的 base 字节证据，不能将差异直接归因于 allocator，更不能初始化 base、修改故障数学或放宽逐位门禁。

ca44 只修改 C11 测试收尾：完整故障对照不一致时，先保留比较结果，再正常 clean；仅 clean 成功后发恢复请求并检查审计，最后仍以原故障差异返回失败。clean 失败不发新请求；恢复不一致仍拒绝；只有全部条件通过才加入完成列表。四个 CPU 用例覆盖这些分支。

ca44 另增加 KV writer/reader 纯审查片段及测试，尚不接准入、不授权开启。ca43→ca44 既有产品文件逐字节不变；清单见 ca44-byte-comparison.json。rc1、Native、公开名、参数、标签与 LATEST 不变。

后续先完成 ca43 KV 只读取证，再以 ca44 补齐 C11 恢复原件。若故障对照仍不一致，保留单项阻塞，继续独立 KV 契约工作，不以 clean 成功代替完整验收。
