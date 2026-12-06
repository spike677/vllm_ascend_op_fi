# CANN 9.2.1 Native 无设备构建

标准 A3 arm64 镜像固定 digest：fae1284bda31842e712d203964f4dcefea9afe4deab20c5c4f6ae7a41ab5968c。镜像 config ID 为 77aea90962507771cfaf5304c926ee3f3539907eb59d37edb560177e7e7b4033。

两个库已在该镜像完成 g++ 11.4.0 编译、ELF/导出符号检查及 ctypes.CDLL 加载。hccl_version.h 明确为9.2.1，头文件SHA和全部命令见 build.json。编译和检查耗时3.904秒，不含下载及首次容器创建等待。CPU地址绑定测试报告 actual_npu_calls=0；dlopen 不调用注入/清理/ACL初始化函数。

container-review.json 证明没有设备、没有模型挂载、非privileged、网络none，只挂本任务构建目录。容器已退出，ExitCode=0。

|产物|SHA256|
|---|---|
|libdcat_postwrite.so|d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274|
|libb3_hccl_quant.so|2d0480efea58bc42fff1fd28b6bd370ef289f35fb37d460c94097d3a9f445bb3|

postwrite 库字节碰巧与旧库相同，不能由此迁移镜像、CANN或A3资格。标准A3镜像不等于黄区无RepoDigest的a3-lmcache-plus现场镜像。上卡、负例及正式登记在黄区现场完成；52个TBE生成文件仍等待逐项SHA/构建批次。没有修改124驱动、固件或冻结c22。
