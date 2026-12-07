# M05 多镜像兼容开发包

产品源码提交：eaaafee5922206f94418ab5d9e92cbba49f1943a。
不是 rc1 发布、不是 rc1.1；不打标签、不切 LATEST、不登记资格。rc1 与截图实例保持不变。

先核对包外 SHA256SUMS，再解压，核对包内 MANIFEST.json。候选源码清单与 CPU、安装、M06 A2 回执 SHA 必须一致。

在新的隔离容器里安装 baseline-wheels/ 下的三个原字节依赖 wheel，再安装 candidate/ 下的候选 wheel；使用 --no-index --no-deps --no-compile，不修改正在服务的 rc1 环境，不挂源码 PYTHONPATH。三个依赖包是 A2 测试实际使用的基础文件，精确 SHA 见 baseline-wheels/dependency-identity.json。

candidate/input.tar.gz 保留候选的完整源码/测试清单和原始打包输入；它是开发原件，不需要放入服务 PYTHONPATH。tools/ 和 docs/ 是取证工具及使用说明。安装后按 docs/m-environment-usage-20261207.md 生成本地模型/软件/安装身份，执行无设备预检，然后配置与该模型对应的验证请求。

A2 M06：0.26 TP2，15 个正例＋1 个零命中负例；完整 logits/回答恢复，全 rank 审计归零。原件目录和 SHA 见 m06-seal.json。全量 65 名显示不等于全量 65 项本候选实测。

0.30：12 项公开源函数体 CPU 对照及运行时契约已准备；实际 .87 分支尚待现场验证，PCP/SP 行归属等缺证分支保持 unknown。按 docs/m4-yellow-030-observation-and-acceptance.md 执行。

native030/ 是另一个已校验的 CANN9.2.1 环境组合包，只完成无设备构建/依赖/符号检查。A2 M06 使用原来的 CANN9.1 Native 库；不能将 A2 结果迁移为 .87 的 Native 实测结果，也不要在 A2 替换为 native030/ 的库。

M7 export-cfe / M8 模拟器保持 PENDING_YELLOW_Y1_RULES。使用 registry 入口做开发验证，不把占位符预期转换当作正式 ELF 已验证规则。
