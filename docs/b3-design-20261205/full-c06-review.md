# B.3 c06 开发候选检查点

CPU 91/91通过；包内31个产品模块逐文件SHA与清单一致。只做冻结前准备，没有标签、发布或LATEST切换。

- 源清单：`6c0b0396fb1996aaa8c6db3d821d8dfacf77ea6a51181fde8ca2eb114bf878db`
- 候选归档：`51d270de33218eb44442914f2ff87bbc1e57e0499bf262116b6dbd18b71c2446`（64文件）
- wheel：`264673f7b7154730c93906fc60af33f9ae9e004609c72c2b210a0cff857f3deb`
- 本地目录：`.codex-tmp/b3-full-c06/`
- 无设备安装、NPU：未执行，等待增量包上传授权。c05原包和73项CPU记录保留不变。

新增：瞬态/logits验收事件链（CPU参考、真实消费者、原字节恢复、owner/代际/分页）；未接好验收链的类型在acceptance模式拒绝开启。日常模式不因这一开发边界改变。logits观察统计不再计为模型消费者，已补负例；旧c04中generic.logits.nan和row19的消费者证据暂挂，回答异常和恢复原件保留。

B8执行器使用一份8-prompt completion，按choice index及0.26实际子请求ID关联，记录双rank真实调度帧、真实消费和恢复；8个串行B1不能通过。执行器尚未上机。帧证据只在measurement开启时保留，最多256帧（日常）/8192帧（验收），截断时拒绝作合批证明。

第39行目前16组回答变化且逐位恢复，但in_proj_ba prefill消费不完整；CPU的同类split/contiguous/custom-op消费通过，不能据此宣称NPU已修好。c06补首个失败的有限操作轨迹，用于下一窗口定位。下一步必须在新候选实例复验，不热改w12。

需要实机核对：CFE去Torch导入后的端到端开关耗时；独立4题效果工具；logits与row19真实消费；row39消费轨迹；Native20合法整行和Native26尺寸诊断；LM-head非owner零写入；日常关闭测量后的速度；B8后续窗口。所有67项验收和新L3尚未完成。
