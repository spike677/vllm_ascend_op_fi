# ca65 宿主调用链与批准范围

2026-12-08。负责人本聊天批准：“批准宿主最小修复，ca65 完整回归”；最新附件 e2899ad0 又明确 ca65 合并 W8A8 与宿主入口修复，替代 ca64 的单独 61 项回归。

## 上传授权与实际范围

本聊天此前询问：“将本轮 B.3 契约适配 ca01 包（234 个项目源码/测试文件及 wheel，不含模型或凭据）上传到 124／npu-dual 的本项目验证目录，并允许后续同范围增量，用于无设备检查和 A2 验证？”负责人回答：“授权本包及后续同范围增量”。这次仍是该 B.3 契约适配任务、同一个 124 验证服务器、同一个项目目录；不是黄区安装。

本次上传目录：`/home/dcat-q38-full-20261201/b3-pilot-minimal-r1-20261205/v11-contracts-20261207/ca65/`。467 个项目源码/测试文件、wheel、CPU 回执、清单；不包含模型、凭据或其他项目。外部检查脚本放在同级 `ca65-no-device-026/` 和 `ca65-no-device-030/`。具体逐文件范围与 ca64 字节差异见 `ca65-upload-scope.json`。

自动审批第一次以“未明确授权这批 ca65”为由拒绝上传。上述为本聊天已有授权的原文，结合本次最小修复及完整回归批准用于重新核对范围；并未新增目的地或绕过拒绝。

补充：第二次审核仍拒绝后，负责人已明确回答“授权 ca65 上传并继续验证”，具体覆盖 467 个源码/测试文件、wheel、无设备检查脚本和本项目验证目录。随后上传通过审核，远端归档 SHA 已核对。

## 完整宿主调用链

| 边界 | 0.26 | 0.30 | 检查方法 |
|---|---|---|---|
| 启动选路 | 安装版 vllm `0.26.0`（可带构建后缀） | 安装版 `0.30.0`（可带构建后缀） | 显式版本表；未知版本拒绝；import 失败原样抛出，无回退 |
| CLI 初始化 | `openai.api_server.cli_env_setup` | `serve.utils.api_utils.cli_env_setup` | 真实安装导入与调用 |
| 参数解析/检查 | `openai.api_server` 导出的 parser、make、validate | `utils.argparse_utils.FlexibleArgumentParser` + `launchers.cli_args` | 相同 39 个 argv；未知参数 exit 2；不创建模型 |
| 主服务入口 | `openai.api_server.run_server` | `launchers.api_server.entry.run_server` | 源码引用核对；无设备不执行服务启动 |
| 应用工厂包装 | `openai.api_server.build_app` 的真实调用全局字典 | `launchers.api_server.entry.build_app`，由 `build_and_serve` 读取 | 真实 factory 创建 FastAPI；确认调用者全局字典和包装位置；不能只改兼容转发模块 |
| 应用状态 | engine_client、openai_serving_chat/completion | `init_app_state → init_generate_state` 保留对应属性 | 读取源码；无设备用受控引擎替身验证 ASGI，不声称模型实测 |
| 请求协议 | `openai.chat_completion.protocol` / `openai.completion.protocol` | 相同路径 | 使用真实 Pydantic 请求类型 |
| 生成错误协议 | `openai.engine.protocol.ErrorResponse` | `serve.engine.protocol.ErrorResponse` | 同版本选路；真实 ErrorResponse 经生成路由返回 HTTP 400 |
| 普通生成入口 | B.3 路由排在原路由之前；原控制及生成逻辑 | 同一包装与顺序 | completion/chat 成功及错误；readiness |
| 暂停/恢复 | `/pause?mode=wait&clear_cache=false`、`/resume`、`/is_paused` | `serve.dev.rlhf.api_router` 中存在对应入口 | 源码只证明声明；真实排空/恢复留待批准的 NPU 窗口 |
| Worker RPC | 原 `demoncat_b3`、原底座和绑定门禁 | 保持原协议，现场仍须证明 | 本候选不改 Worker、故障数学、参数、Native |

## 验证及顺序

ca65 相对 ca64 只改一个产品文件 `dcatpfi_tools/b3_serve.py`，新增一个入口测试文件、扩展一个 ASGI 测试文件。CPU 675 项无失败，本机缺服务依赖跳过 4 项；相同测试将在两个无设备镜像中补齐。第一次本地沙箱运行记录保留，未修改测试以规避限制。

ca63 Native 窗口先完成。ca65 两个镜像的无设备检查通过后，在 0.26 用新进程、新绑定完整重跑 61 项，不迁移 ca63 的通过项。其后才报批蓝区 A2+0.30 的 R1 21 项、R2 8 项；启动前出影响预测，结束后按 fixed_layer 对比实测和人工耗时。跨版本数值差异单列，同实例恢复仍要求逐位一致。

.86 方案暂不送审或发送，等蓝区 0.30 通过后按同镜像、同 ca65、910B3/驱动 26.1 更新。.87 仅准备 kit-a5 只读任务书，不注入。0.30 的两个通信名字及 sampling.noise_bias 暂只登记，排在 .86 后。无标签、无 LATEST 改动、无 L3 授权。
