# 0.30 宿主启动入口缺口（未修改产品）

2026-12-08 无设备预检发现：ca64 的 W8A8 类型识别修复不足以让当前宿主入口在 0.30 启动。这是独立的宿主 API 迁移缺口，不是故障数学或已完成的 0.26 回归失败。ca63、ca64 字节保持不变；已批准的 ca64 全 61 项仍按原计划进行。

## 可核对的事实

镜像固定为 `sha256:74224d25260decde6abdd26c6ebc383faadbaf792115631bdbe966793742c4db`。两个容器均无设备、无模型挂载、无网络，已退出。三个产品包从安装目录定位，没有使用候选源码目录作为导入路径。

| 当前宿主引用 | 0.30 实际情况 | 影响 |
|---|---|---|
| `openai.api_server.cli_env_setup / FlexibleArgumentParser / make_arg_parser / validate_parsed_serve_args` | 四个属性均不存在；真实 main 从 `serve.utils.api_utils`、`utils.argparse_utils`、`launchers.cli_args` 导入 | 当前 main 在 CLI 初始化就会失败；本次检查器先调用 parser，实际捕获 AttributeError |
| 在 `openai.api_server.build_app` 上安装 B.3 包装 | 兼容模块仅转发 `build_app`；实际 `build_and_serve` 在 `launchers.api_server.entry` 的全局字典读取 `build_app`（第 136 行） | 只改兼容模块属性不能把包装装到实际调用位置；必须单独处理真实应用工厂 |
| `openai.engine.protocol.ErrorResponse` | 原路径不存在；实际定义在 `serve.engine.protocol` | 即使启动入口修复，生成路由仍会在此导入失败 |

已跟踪应用状态的初始化链：`init_app_state → init_generate_state` 仍设置 `openai_serving_chat` 和 `openai_serving_completion`，不能因为前一个文件里没有直接赋值就报告字段消失。chat/completion 请求协议路径仍存在。pause/resume 路由声明仍存在，包含 `mode` 与 `clear_cache`；这些是源码事实，不是排空、恢复或控制协议的实机通过证明。

## 两次无设备对照

- 原入口：[失败回执](ca64-030-launch-arguments-legacy.json)。`ARGUMENT_PARSING_UNPROVEN`，保留首次错误和原工具 SHA。
- 真实 0.30 parser：[解析回执](ca64-030-launch-arguments-native.json)。同一组 39 个 argv 元素通过解析，未知参数返回退出码 2；TP2、eager、8192/8、prefix off、async off、chunked prefill、seed42 等显式参数未变。
- [原件 SHA 索引](ca64-030-launch-raw-sha256.json) 保留两份封存清单及额外提取源码的 SHA。工具只解析参数，没有创建 EngineArgs、加载模型、执行请求或修改应用工厂。

参数可以解析不等于 ca64 宿主可启动，也不等于 0.30 绑定、消费或恢复通过。跨环境实测通过仍为 0。

## 后续修复边界

这超出已批准的“仅在 capability_inventory 增加 W8A8 完整类名”的范围，目前只登记，不改候选。若后续批准宿主适配，应在新候选中显式选择已审运行时入口：CLI 函数、实际应用工厂和 ErrorResponse 采用同一套路径；保留旧 0.26 路径，不用任意 import 失败后的静默回退，不改 Worker、故障数学、参数和 Native。

修复前需补完整的宿主调用链清单；修复后先做 0.26/0.30 的无设备导入与参数负例、应用工厂和错误返回检查，再按审批确定实机回归范围。当前 0.30 窗口提案增加此项阻塞；不能用启动脚本临时 monkeypatch 绕过候选身份，也不提交黄区执行。
