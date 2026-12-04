# r4 交接：黄区当前 r2 测试继续

固定 LATEST 保留 r2，本目录用于蓝区r4冻结和截图准备，黄区继续当前r2任务，后续等待负责人确认B.2交付。今晚不启动截图服务。若负责人另行指定使用r4，应从独立目录运行host_setup.sh，不覆盖仍在运行的r2。保留黄区ELF和已修正的现场启动配置，不恢复旧r1启动器。

命令格式不变。默认 stdout 是简要文字，最后一行为 JSON_FILE=/绝对路径。T1–T7 从该原件读取结果，不再对屏幕文字 json.loads；同次操作的 JSON 无需重发 RPC。yellow-compat/read_operation.py 可直接读取保存的 stdout 并核对退出码，kit_tests.py 是原 T 表的读取迁移参考。ELF 语法错误未进入 registry 时仍按原返回码判断。

先校验主包 ZIP、manifest、套件 SHA。重点检查 T1/T2 的旧重复 CFE、按名调用、实际 profile；随后按原现场标准检查效果、clean 和负例。A2 验证不构成新的 A3 资格。当前仅 7/14/30/40 在最终 r4 显示路径复测；其余截图由负责人按 profile 手动执行，不自动填写通过。

截图用标准 JSON curl，不附 logprobs；clean 的恢复摘要代替审计截图，完整审计保存在 JSON_FILE 中所指的 audit.original。报告 2.2 说明等待时长和 resource_tracker 退出提示。机制、Worker、Native 与 r3 字节一致。

标签：`blue-q38-a2-v1-p5-b1-20261204-r4`

发行提交：`fbfe31b42f6de63e756ee67c091ca3e1ef6aec56`

ZIP SHA256：`42b80f488737f6a64547043de272274455541774fcd554d848b9cdf8b3dce7a2`

manifest SHA256：`2ecc2c82000e471e0a43491abda73f3e3a3db7ffb8f2cfd31d38a3f7435aef2f`

套件 SHA256：`a99642dd1a3c0625027bd5d6d00992d97191f6e927ced7a1d0c3a7f03afced14`
