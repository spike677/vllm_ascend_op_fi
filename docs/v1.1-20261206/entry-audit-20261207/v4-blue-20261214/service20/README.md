# Qwen4 与 DeepSeek V4.1 交付索引

本页只索引两款模型的迁移进度。正式验收候选尚未发布。保留 [选择服务主线的决定](decisions.md)、[Qwen4 41 行](q4-41.md)、[V4.1 41 行](v41-41.md) 和 [逐变体目录](catalogue.json)。库行、公开名、实际部署、计算机理、推理效果和资格分别核对。

## 安装顺序及边界

1. 先在独立环境做[只读发现](../upgrade19/)，制品为 `dcatpfi_field-0.1.0.dev1-py3-none-any.whl`，SHA256 为 `1e5714717b9d6783468262d2fb9d91c1bf67f12f948669f4393d8108c004f12b`。先记录实际镜像和启动参数，不能用同名标签代替身份。
2. 历史开发基线为 `yellow-kit-q4-r1` 的 [Qwen4 ZIP](../field18/q4-field18-f202cd51719e.zip) 和 `yellow-kit-v41-r4` 的 [V4.1 ZIP](../field18/v41-field18-839fe369570b.zip)。两份完整摘要、包内文件和 28 + 25 行的原始差异见 [Qwen4 基线](../upgrade19/q4-baseline.json)、[V4.1 基线](../upgrade19/v41-baseline.json)。只作环境准备与授权普查。旧 V4.1 的 tools/PASS 会先作两次注入，只读工作不得执行该路径。
3. 另备全新环境安装唯一产品 wheel。首轮专项制品 `0.5.0.dev2026121501` 来自 `0b0c49e41f353c0dc970364113ea91e1ea512533`，SHA256 为 `3d0c44bce173a7058759d73f1f423336029abf33bb121e7c339edadd28c289b9`。它含量化投影的 8 行 9 变体。两次从 Git 归档构建结果相同，397 个 Python 文件逐一核对。覆盖包或普查包残留时拒绝启动。见[离库安装、升级与回退](install-dev1.json)。
4. [原生入口](native-usage.md)对应 `0.5.0.dev2026121503`，提交 `3742376ed7a4d09b7a54fdb913b9e13ceb242668`，SHA256 为 `7927a37d70666073fee89c797bf868ca55aa2eb0310f60b937d0495b5067ae32`。含通用插件、中间件、Worker 扩展与独立 Unix socket。两次构建同摘要，399 个 Python 文件均与源码一致。见[安装与回退](install-dev3.json)。
5. 蓝区执行器和窗口控制器随验证输入清单分发，不装入产品环境。服务加载产品，执行器只调用安装后的命令和业务接口。按窗口记录工具摘要和原始归档摘要，旧开发窗口的启动方式和附加观测与用户原生命令分开验收。两版只有八个 Python 路径变化，[复用依据](measurement-reuse.json)限定到原语、工作参数、实际消费者、站点、镜像及有效配置均匹配的专项测量。原生入口独立验证。

## 可核对的范围

- [归属总表](ownership.json) 对应 [模块逐件清单](modules.tsv) 和 [169 个重叠路径](overlap169.tsv)。以清单中的 Git 版本为准。构建会从清单读取禁止项并解析整个 wheel 的 399 个 Python 文件，检查直接和间接导入、动态选择及必需插件。清单从 791 个禁止项增至 798 个，原有项全部保留。清单哈希与实测统计见 [安装记录](install-dev3.json)。另核对 4 个发行入口和 3 个动态加载类，实际加载另查安装回执。旧 position_admin 和 engineering_closure 的开发依赖已排除。历史实现与实验原件留在原处。
- [约束扫描](constraints.tsv) 按源码 SHA 及行号列出 27 个服务、适配与验证文件的字面量候选，分类是审查提示。层选择、几何、角色、量化格式和受审框架版本集中在 service_profiles。真实组成员从 Worker 读取，TP8 只有控制试验。NZ 格式、独占存储和实际维度仍逐对象检查。强度按语义版本固定，验证样本的长度及并发不决定服务容量。
- [Qwen4 实测](r5-review.json) 为原生业务请求、安装后的 dcat 和专用开发启动器。9 个变体均有 dcat 证据。[CFE 复核](r6-review.json)含 7 个变体，第 21 行[首错与状态重判](r6-drift.json)保留原 FAILED，清理后状态及新请求通过，未判定单次输出差异的根因。第 31、37 行需补 CFE。[V4.1 小样](v7-review.json)的 8 个变体有两套命令证据，共享尺度需另验多请求。CFE 使用导出模板的三个操作，黄区真实 ELF 单列。第 10 行的[旧尺度传递首错](../upgrade19/row10-followup.md)留档结案，与两项新语义分开。
- [Qwen4 原生启动首次失败](n1-review.json)发生在 Worker 初始化。执行工具清空镜像 PYTHONPATH，导致两个 rank 无法导入 acl.rt，未注入。修正工具后复查 CANN 依赖。
- [四份镜像的启动路径](native-sources.json) 只记录源码。V4.1 [0.32rc1 A3 安装预检](van2-review.json)在无设备容器核对原生插件、CANN、命令行、模型注册与请求格式。A3 现场的闭源算子、真实权重、设备数及 TP/EP 控制待现场确认。原生 vllm serve、服务私有管理 socket、关闭测量的逐项回归和其余迁移批次均需另附实测。
