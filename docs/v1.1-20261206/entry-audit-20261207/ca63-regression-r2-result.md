# ca63 R2 单一候选独立复核

8/8通过，失败0，新进程重新建立底座和权重绑定。窗口1641.01秒，服务已关闭，不授予L3。

源码清单 `5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`。原件包 `b2c0a58a8bc75962182c73e54e8311e36904a03b18b9d6e85e53e1ee8d530cbe`，101314379字节；原件清单 `979d5852850e44020b91d93b4815cc1d3cc7ff5b300af710c80ad0a6346b97ab`。

|名字|各rank applied/consumed|inject秒|clean秒|
|---|---|---:|---:|
|weight.requant_bias|r0=16/1536；r1=16/1536|5.362|0.996|
|weight.sign_corruption|r0=16/1536；r1=16/1536|4.709|0.991|
|lm_head.vocabulary_collapse|r0=1/84；r1=0/84|3.856|0.653|
|weight.scale_corruption|r0=32/1536；r1=32/1536|3.892|0.672|
|weight.bitflip_sign|r0=16/1488；r1=16/1488|4.552|0.988|
|weight.zero|r0=16/1536；r1=16/1536|4.435|0.991|
|weight.random|r0=16/1536；r1=16/1536|4.737|0.986|
|weight.precision|r0=16/1488；r1=16/1488|4.749|0.994|

独立复核确认：参数原始/故障/恢复字节SHA、实际词表分片、逐项消费、请求顺序/seed/参数、c22完整回答和logits逐位对照、每项及最终双rank零审计均通过。LM-head合法零写入按实际非归属rank证明单列，其他目标applied>0、consumed>0、failed=0。

[复核JSON](ca63-regression-r2-independent-review.json) · [取件回执](ca63-regression-r2-receipt.json)。R1+R2共29/61，当前部署关闭后0/65。
