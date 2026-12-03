# P5-B.1 黄区独立交接套件

先检查上级 LATEST.json 是 READY，再校验主包和本套件 ZIP 的 SHA。只在新建专用容器运行，不接用户流量。产品 wheel、机制、Native 和 P5-B.1 ZIP 不改。kit/vendor 是随套件携带的部署与观测辅助代码，来源和 SHA 在 kit-manifest.json；所有产品导入必须来自容器内 /opt/dcat-kit-site。

1. 解压主包到 yellow-86.env 的 KIT_RELEASE；本套件可以位于任意目录。
2. 核对 yellow-86.env 中全部现场路径与参数。设置 KIT_CONFIG=/绝对路径/yellow-86.env；有适合的 Python 时可设置 KIT_PYTHON。脚本自动寻找 Python 3.10 以上版本，找不到会拒绝并给出提示，不升级系统 Python。
3. 依次运行 `sh host_setup.sh`、`sh start_service.sh`、`sh run_all.sh`、`sh rollback.sh`。每步失败即停，保留 report 和 raw，不继续下一步。恢复失败时先保持服务隔离。
4. run_all 默认只运行 T0–T7；`--with-optional` 添加 T8/T9；`--tp4` 最后追加 T10。蓝区不运行 T10。逐项运行使用 run_T0.sh 至 run_T10.sh。可给任何脚本加 --dry-run，明确只检查配置、路径、SHA和语法，不产生 NPU 通过结论。
5. 把 KIT_ROOT 中 yellow-report-时间.txt 全文贴回；原件留本地。每个 stdout/stderr、HTTP响应都记录 SHA；kit-state.json 保存断点。已通过阶段在同一配置和套件身份下可跳过，原件改变会拒绝。修改配置或套件后使用新的 KIT_ROOT 和容器名。

可信初始化由专用 Worker extension 调用已发布本地接口，vLLM 源码不改。collective RPC只在容器回环地址使用，容器 network=none；宿主通过只允许root访问的Unix socket接入。宿主保留鉴权，用户输入不能创建 authority、许可或provider。按现场读取每个rank硬件、软件、量化文件和权重索引；持久census由实际模型请求产生。原蓝区正式登记保持原字节，黄区不同的环境显示 UNVERIFIED_ENVIRONMENT，不获得正式资格。

T2的49项报告分清技术适用性与当前串行文本profile是否已配置。视觉、B8、8K专用接线和通信profile不能由本次文本服务替代；对应show/enable返回明确不适用原因。预判表不是资格。T9只扫描当前服务中真实可用项；一次请求没有效果就如实失败，不为了通过调整阈值。

T3 采用32token研究演示；历史4token资格不扩写。T4/T5采用4token，比较文本与top-5概率，不要求黄区量化制品的数值等于蓝区。T7为18.api_half连续30个请求，query小于256KiB并核对请求数、clean和零资源。测量端与故障生命周期独立，T8显式基线/开启/测量/关闭/报告。

每个服务窗口最多7200秒，默认7000秒。启动前/home低于15GiB直接拒绝；不删除历史原件。超时停止本套件容器，不影响其他服务。rollback核对容器ID/标签和CFE当前SHA后才操作；恢复原CFE及原包装脚本。默认保留venv、原件和已停止容器，不自动删除。若希望清除新建venv，先确认kit-state.json中的venv_created=true并由部署负责人手工处理，不能删除借用的环境。

“服务就绪”包括模型加载、真实 census、所有当前适用项的逐 rank 能力查询；模型 /health 成功还不代表套件就绪。该阶段等待上限为2400秒，并受总窗口预算约束；没有缩短或跳过任何能力校验。阶段失败即回滚，不能用已启动模型替代 T0–T7 通过。

蓝区实跑使用独立的 /opt/tool_0113_kitcheck/dcat/、venv和socket目录，与冻结截图版本隔离。模拟dcat仅作蓝区套件验证，不冒充黄区ELF实测。

Docker overlay 文件可能导致 `/proc/maps` 的设备号/inode 与 stat 不同。启动工具从同一固定镜像提取 libascendcl.so、libruntime.so，核对源文件和副本 SHA，再只读绑定到容器的原始路径；记录在 mapped-runtime/manifest.json。不修改宿主 CANN、不更换库内容、不绕过映射校验。可信初始化加载这两份库但不开启任何 Native 注入，产品仍核对真实映射及 CANN 9.1 元数据。
