# ATK 实例恢复失败：时间线

范围是两个窗口、共四个初始实例，不是同两个实例反复失败。本任务执行 docker stop，未执行 docker rm；但 stop 可能触发外部队列回收，不能据此排除间接影响。

| 窗口 | 开始（北京时间） | 结束约值 | 初始实例 | 恢复 |
|---|---|---|---|---|
| qwen38-w05 | 2026-12-09T15:09:52.716837+08:00 | 2026-12-09T15:16:02.394640+08:00 | /ptq_02ce82e595c6c57e_op22-r1-010851-aclnnLogicalOr-c03-a1_dev5_slot0_c586959b | docker start exit 1；后续 inspect No such object |
| qwen38-w05 | 2026-12-09T15:09:52.716837+08:00 | 2026-12-09T15:16:02.394640+08:00 | /ptq_02ce82e595c6c57e_op22-r1-010851-aclnnInplaceMaskedFillScalar-c03_dev2_slot0_7e13075d | docker start exit 1；后续 inspect No such object |
| qwen4-w01 | 2026-12-09T15:18:14.421458+08:00 | 2026-12-09T15:29:58.252493+08:00 | /ptq_02ce82e595c6c57e_op22-r1-010851-aclnnLogicalOr-c03-a1_dev2_slot0_a8be2490 | docker start exit 1；后续 inspect No such object |
| qwen4-w01 | 2026-12-09T15:18:14.421458+08:00 | 2026-12-09T15:29:58.252493+08:00 | /ptq_02ce82e595c6c57e_op22-r1-010851-aclnnInplaceMaskedFillScalar-c03_dev5_slot0_f1e0f88c | docker start exit 1；后续 inspect No such object |

完整 ID、设备映射、原件 SHA 在同名 JSON。窗口开始/结束时间不是确切 stop/destroy 时间；原执行器没有保存每条 stop 的时间及 daemon 删除事件，无法从这些原件证明删除者。

交负责人转告 ATK 作业方：请按四个容器 ID 核对外部调度器 stop/exit/destroy 处理。不要把退出/自动回收直接写成人工误删。

最新决定：仍允许在原授权范围内阻止卡 2/5 的 ATK；新窗口补存停止前 AutoRemove/RestartPolicy/设备映射、命令回执和时间。窗口结束撤销隔离；原实例不存在时如实记录，不自动伪造重建命令。V0 无定时启动。
