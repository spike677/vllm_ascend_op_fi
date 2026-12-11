# E 镜像取证与无设备检查

| 对象 | 本轮结果 | PC 原件 |
|---|---|---|
| 0.26 | 已补齐源码、头文件、符号及 S1/S2；本轮复核 PC 清单 | D:/CodexArchives/framework-images/v0.26.0rc1-7265a3a08bba |
| 0.30 post2 A2 | S0/S1/S2 已通过并校验；本次新增临时产物已清理 | D:/CodexArchives/framework-images/v0.30.0.post2-947ea1f45331 |
| 0.30 post2 A3 | 固定 manifest 镜像下载 105 秒；27,512 文件逐项 SHA 校验；六项导入和 postwrite S2 通过 | D:/CodexArchives/framework-images/v0.30.0.post2-a3-a7ab08f1f7e8 |
| 既有 P3 镜像，CANN 9.3.0.P253 | postwrite + HCCL 库编译、CPU 桩测试、ELF/符号和 dlopen 通过；未挂设备 | D:/CodexArchives/framework-images/existing-p3-0e8b443dc96e/cann93-s2-r1 |

A3 首次下载在两小时界限停止，记录保留；第二次通过备用源下载同一个 manifest，并核对同一 config ID，不改变镜像身份。回传、解压及逐文件 SHA 全部通过后，只清理这次新增的 A3 镜像、两个退出的无设备容器和两个临时提取目录；审计目录保留。清理后 /home 剩余 89,443,151,872 字节。既有镜像、模型、实机原件没有删除。

CANN 与 HCCL 的版本号单独核对：SDK 版本以 ascend_toolkit_install.info 为准，HCCL 头文件另存 SHA。CANN9.3 构建产物没有替换实机 Native 库；S2 不代表 NPU 兼容或资格登记通过。完整命令、编译输出和归档 SHA 见 cann93-s2.json 及相邻原件。
