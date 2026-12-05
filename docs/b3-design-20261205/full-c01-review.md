# 完整候选 c01（开发验证，不冻结）

产品源码清单 SHA：`86d78364c8b5715662bab8a839ea05aee751c01a3c423f8385d8f9cb95a232e3`。
增量 wheel SHA：`b08fd4092c8beae06047d22879c138419c9e943fa6840541c62e43e756a4585d`。

本地与独立无设备容器均为 57 项 CPU 检查通过；无设备检查逐文件核对安装目录中的 B.3 源码，未从源码树代替安装包导入。Native HCCL 新库已编译，CPU BF16 INT2 数值对照通过；尚无新候选的 Native NPU 通过结论。

新增产品文件只在 `fault_injection/b3/`、`dcatpfi_tools/b3_*` 和 Worker 扩展 `b3_*`。原 B.2 产品文件对基线 `616cc3b1` 未变。c01 使用既有 Native region 库 `d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274`，不重编、不修改旧库。

控制负例覆盖单 rank 拒绝、缺 rank、RPC 超时、其他控制器暂停、暂停结果不明、控制排空取消以及重复 inject 后业务入口继续。完整 logits 按实际 `input_batch.req_ids` 的顺序关联请求，不能用调度字典顺序替代。测量记录限制为 32 MiB/rank，超过后标记证据失败，不截断后宣称通过。

w10 在注入前因启动脚本清除 CANN 的 Python 路径退出；两个 Worker 均报 `No module named acl`。这属于启动配置错误，无设备检查此前没有覆盖实际 Worker 模块导入。w11 将清空路径放到 `source set_env.sh` 之前，并在启动服务前检查 `acl` 和实际 Worker 模块导入。候选 wheel 和机制字节未改，w10 原件保留，隔离已撤销。

服务器执行器独立固定工具 SHA，顺序为 3、14、23、9、22、26、19、28、40、41 和通用代表项；8 题分别生成 4/8 token，保存基线、故障、恢复、完整 logits SHA、真实消费计数和审计。每项完成写断点；失败只取证、标准清理和暂停，不自动修代码。它的开发检查不产生正式资格，67 项验收登记仍未开始。

待负责人决定：`b3.row17.spatial_padding` 的 padding=15 会使 16×16 patch 输出变为 2×2，与“保持 1×1 网格”冲突。该项在 configure 前拒绝，未自行裁剪或修改参数。其余项继续。

当前进度与窗口以 [任务表](b3-tasks.md) 和 [状态文件](pilot-state.json) 为准。无标签、无 LATEST 切换。
