# C32–C35 权重与词表分片组

候选 ca21；源码清单 `aff6c52f5071d515b06d33ccee3547eb752acc92c2255ffcacfe1ef2ef44a9e2`。本地 446 项（443 通过、3 项转镜像），镜像无设备 446/446。ca20 仅无设备测试导入失败，没有上卡；修正测试加载方式后，ca20 与 ca21 的 89 个 wheel 文件内容逐字节相同。

- C32：记录实际 quant_method.apply 的参数引用、权重或 scale，以及真实 QMM 消费。完整 schema、参数角色、同层同帧均须对上。
- C33：读取实际 TP 全组成员和每个 rank 的原词表、padding、added-vocab 八个边界；不按 TP2 猜测。CPU 覆盖 1/2/4/8 rank 与非连续成员。非所属 rank 只允许有完整词表归属证明的零写入。
- C34/C35：先在模型参数相同布局的私有缓冲上走现有 snapshot ABI 写入、恢复，模型本身不写；这只用于建立入口契约。之后每个名字必须真实 inject/clean，记录模型故障字节、原始快照和标准恢复 SHA，不能用私有缓冲或空 clean 代替实测。

A2 顺序：weight.requant_bias、weight.sign_corruption、lm_head.vocabulary_collapse、weight.scale_corruption、weight.bitflip_sign、weight.zero、weight.random、weight.precision。每项使用 c22 的同一组 16 条请求，核对基线/故障/恢复完整 logits 和回答；至少一次捕获真实参数消费者；标准 clean 后字节恢复、双 rank 审计归零。预计新增 4 个契约、8 个名字；13/38 与 29/65 只有实测通过后才能登记。

不改变权重故障数学、参数、公开名及 Native20/26/41、第39行。新增参数观测器、词表归属检查和私有缓冲探测；共享运行时仅接观察作用域和现有控制入口。所有回执绑定当前进程身份；重启必须重建，未授予 L3。

窗口 ca21-parameter-w16 在 ca19 量化组独立复核通过后启动，卡 2/5 空闲且 /home ≥10 GiB，最多 7200 秒，只关闭本窗口容器，不停止其他任务。失败保留首次错误和所有原件；先标准 clean、双 rank 审计；恢复无法证明则停止窗口，不推进后续组。
