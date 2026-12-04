> 行号勘误：variance_under4 归库行 30；原件目录 row-18 不重命名。api_half 归库行 18，尚未完成本轮截图。

# 报告 2.2：时延、边界与退出资源

历史 r2：list fault约108秒，逐个机制查询能力；inject约60秒、clean约27秒，主要是金丝雀基线和恢复逐位校验。r3只缩短回显，不宣称这些等待缩短。进度显示的秒数来自实际等待，阶段来自宿主实际控制事件，不预测未发生的阶段。v1.1再做能力缓存和单控制socket。

query中的请求来源是本次开启周期宿主完成的choices数量：业务、测量、金丝雀分开。测量请求次数不是题数，强制解码可能增加请求；report单列题数。调用计数是rank合计，不是业务请求数；UNKNOWN不能显示为0。无名query代际字段来自宿主组身份，实际Worker租约代际仍以每rank原件为准。

resource_tracker：实际镜像vLLM源码有分配入口：distributed/device_communicators/shm_broadcast.py:286（创建）、304（打开），shm_object_storage.py:132/144及parallel_state.py:2184/2211。本次保护范围的Worker/机制/宿主源文件未发现multiprocessing、shared_memory或Semaphore创建入口。提示由Python多进程资源跟踪器在退出时打印，不能由“62个semaphore、4个shared memory”这两个总数单独认定为注入扩展泄漏。仍须将退出日志与本次进程关闭方式一起审查；没有逐资源创建栈，不能声称已经证明每个资源的所有者。注入资源恢复另以字节、金丝雀和rank审计验证。r3实机退出原件随后附入。

黄区r2正在执行的CFE测试不切换；r3改变屏幕输出契约，套件必须同步使用保存的JSON文件。旧ELF未进入registry的语法错误仍按ELF返回码审查。旧重复CFE按内容SHA合并警告一次，目标冲突仍拒绝。

实机补证（profile显示修正前的完整窗口，最终窗口另列）：`ipc-evidence/` 两次快照都为62个sem、4个psm，名字与大小完全相同。4个psm被vLLM EngineCore/TP0/TP1映射；信号量映射也出现在Worker及multiprocessing forkserver子进程。四项clean与审计全部归零后，容器正常退出（exit0）；vLLM自身关闭路径记录`force killing remaining processes count=1`和`start mode=abort timeout=0s`，随后Python resource_tracker打印62/4。可定位到框架多进程IPC的退出清理路径；不能把该告警当成注入租约/张量恢复失败，也不能声称r3已经消除它。没有逐对象创建栈，不扩大为所有资源创建者的证明。详见ipc-review.json原始行号和SHA。

最终候选 ae94099a 的三项窗口（7/14/30）同样在全部clean和宿主final-audit完成后出现62/4提示；vllm.log第638、640、662–665行记录框架关闭与警告，日志SHA为`b48ec4321acd8a50f5eeaf7224d30a522c3e6eeaa5d1433743e29ea910ba2a1a`。本次窗口正常关闭、隔离已撤销。告警仍存在，不宣称已修复框架IPC关闭。
