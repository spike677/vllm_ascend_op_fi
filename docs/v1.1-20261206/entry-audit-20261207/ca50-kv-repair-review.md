# ca49 失败与 ca50 复测

ca49 完成底座及 C20/C16/C17/C18 绑定（该进程 8 契约、10 名可开启），在首项的第二个故障请求后，离线调用链审查拒绝 `KV_WRITER_INPUT_CHAIN`。这不是 attach 拒绝：正式 inject 已完成真实命中和消费，两个 rank 各层 applied=12、consumed=10、failed=0。标准 clean 成功；两边各 192 个区域的原始/恢复 SHA 相等、审计归零。完整 16 组恢复推理未执行，因此不计通过。

原件定位：slot metadata 父 Tensor 的 version=109，观测器及框架各自生成的完整只读 slice 的 version=0。旧审查从观测器临时 slice 开始，却要求框架 slice 的输入父 Tensor 与它相同。ca50 从已经采到的真实 metadata 父 Tensor 开始，逐条审查原件里的只读 slice；仍严格检查 storage、范围、dtype、实际版本和最终 scatter 输入，不忽略版本、不放行写算子。ca49 双 rank 基线各 64 个、故障各 128 个 writer/reader 关联离线重审通过；这不补作完整故障恢复通过。

另补绑定失效检查：保留实际 K/V Tensor 和 allocation/layout 身份。合法 cache 字节更新不撤销绑定；替换对象、替换底层存储或改变布局会撤销相关契约。CPU 覆盖这三种负例。

ca50 与 ca49 仅 7 个文件不同（含 2 个新增文件），详见 byte-comparison；不改故障数学、参数、Native、命名。CPU 585 项中 582 通过、3 项转镜像；无设备镜像 585/585 通过。新进程按原 10 项执行 16 组 baseline/fault/restored，实际消费、c22 完整回答和 logits、字节恢复与审计均须通过。不会用 ca49 的部分结果代替。

窗口 ca50-kv-w41：最多 7200 秒，启动前磁盘和空闲卡检查；仅停止本任务容器。累计实测故障加恢复仍为 43/65，当前进程可开启数等待现场绑定回包。
