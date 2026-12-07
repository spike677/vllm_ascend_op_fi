# C10 视觉组实测复核

5/5 通过，1103.208秒。A2实测故障与恢复累计38/65，上一完整部署允许38/65、契约16/38。每项16组请求的baseline/fault/restored完整回答及logits与c22一致；真实forward_oot及Conv3d消费通过，双rank applied=consumed、failed=0，标准clean、最终审计归零。

原件包SHA256：4596b9562402e94cc8d276b34d00730cc25ba66002a3edd8b3d16a8e577b6578；清单SHA256：0a573c9fad4ba33374f261c9390d7bc733f0d14b7890bfbf78827107612b0113。独立复核见ca25-vision-independent-review.json。离线工具补入SHA固定的A2底座wheel依赖；未改候选产品或原件。

23:18启动ca27-rope-w21，7200秒有界，仅空闲卡2/5，不安装隔离。原件保留。
