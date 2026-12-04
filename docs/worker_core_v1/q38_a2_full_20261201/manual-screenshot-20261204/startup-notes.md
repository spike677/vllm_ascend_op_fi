# 文本启动差异记录

产品为冻结 P5-B.1-r1，wheel、机制、准入、生命周期与 Native 文件不改。此次只补服务启动工具，供操作者使用原始 dcat/curl/effect 命令。

第一次全清单入口检查没有注入，configure 因 PRODUCT_NATIVE_LOADED_CANN91_UNPROVEN:libascendcl.so 拒绝，正常停机后隔离已撤销。原因是单独运行 7/14/18 不使用 Native 路径，扩为全部文本机制后必须通过 Native 的 map/stat 身份校验。镜像 overlay 的映射身份不能替代真实文件身份。

第二候选复用已验证的启动办法：libascendcl.so 与 libruntime.so 从相同镜像取得、逐字节 SHA 核对，再以只读 bind mount 挂回镜像原路径。没有修改宿主工具链，没有绕过准入或替换库实现。启动前再次验证复制文件 SHA。源镜像 c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702。

工具变化：b1_reference_plan.py 列完整文本名单；b1_probe.py 提供冻结 Native 路径/SHA；b1_demo_controller.py 生成每行真实环境；b1_controller.py 增加上述只读映射；b1_service.py 给 row24 配置与既有测试一致的 temperature=0.8 采样金丝雀。新增工具配置 b1/manual-cann-runtime.json。2000 个既有其他文件逐字节不变。详见 tool-overlay-review.json。

所有手工请求只在本次单独工具环境中运行。该候选不是 r2 产品发行，也不改变原来的 12 个截图冻结文件。旧 8 题/64 token helpers 停用，仅保留历史原件。
