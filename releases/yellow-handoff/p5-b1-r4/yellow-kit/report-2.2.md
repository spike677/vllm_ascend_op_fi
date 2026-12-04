# r4 报告说明

推理请求经测试入口转发；截图版本 r4。原 4 题 NLL/PPL 数值算法未变。主项 7 是 MLP，18 是 api_half，30 是方差档；28 denominator_replay 未实现，35 仅 query partition 代理；39mr 是有限精度现象代理。完整 49 项分类见 descriptions.md。

已发布 r3 的 source/IPC 证据保留在原发行目录，本版不冒称消除了框架退出的 resource_tracker 提示。恢复以本次字节、资源及新请求逐位证据判断。r4 控制等待行为未变；query 仅显示宿主记录的业务请求数，来源未完整关联的算子调用数不显示。B.2 将恢复校验移入测评，并直连业务 API。
