# ca63 R1 单一候选独立复核

21/21通过，失败0。新进程完成模块13+量化8，max-num-seqs=8；未迁移历史结果，未授予L3。窗口3742.55秒，服务已关闭。

源码清单：`5cd5c745dd10f07cc69c18902b2aa49de384596da6d930280a52490cfc2d362c`。

原件包SHA256：`658bf43da0dfb54c780a477e20d03ceaa64d55b6668a07778e843b0cce4f36bc`，137795776字节；逐文件清单SHA256：`f7a630ebfea488ded0832c54528936345eb9f9359e083615ccafdce858bbe811`。

|名字|状态|两个rank各自的applied/consumed|inject秒|clean秒|
|---|---|---|---:|---:|
|activation.swiglu_precision|通过|r0=5952/5952；r1=5952/5952|4.009|0.327|
|mlp.contribution_loss|通过|r0=6144/6144；r1=6144/6144|3.776|0.319|
|norm.output_gain|通过|r0=12288/12288；r1=12288/12288|3.756|0.324|
|projection.nonfinite|通过|r0=96/96；r1=96/96|3.574|0.309|
|norm.variance_over|通过|r0=12288/12288；r1=12288/12288|3.745|0.351|
|norm.variance_under|通过|r0=12288/12288；r1=12288/12288|3.748|0.333|
|activation.bitflip_sign|通过|r0=23808/23808；r1=23808/23808|4.396|0.352|
|activation.bitflip_exponent|通过|r0=24576/24576；r1=24576/24576|4.347|0.345|
|activation.zero|通过|r0=24576/24576；r1=24576/24576|4.076|0.357|
|activation.random|通过|r0=24576/24576；r1=24576/24576|4.486|0.356|
|activation.precision|通过|r0=24576/24576；r1=24576/24576|4.545|0.353|
|activation.nan|通过|r0=24576/24576；r1=24576/24576|4.315|0.343|
|activation.inf|通过|r0=24576/24576；r1=24576/24576|4.359|0.353|
|projection.input_attenuation|通过|r0=18432/18432；r1=18432/18432|3.947|0.333|
|quant.scale_overestimate|通过|r0=18432/18432；r1=18432/18432|3.986|0.337|
|quant.activation_requant|通过|r0=18432/18432；r1=18432/18432|4.217|0.345|
|quant.saturation|通过|r0=18048/18048；r1=18048/18048|4.180|0.334|
|quant.requant_path|通过|r0=18432/18432；r1=18432/18432|4.208|0.334|
|quant.scale_transfer_corruption|通过|r0=18432/18432；r1=18432/18432|4.020|0.347|
|quant.rounding_bias|通过|r0=18432/18432；r1=18432/18432|4.211|0.335|
|quant.batch_scale_crowding|通过|r0=2304/2304；r1=2304/2304|5.619|0.338|

每个目标applied=consumed>0、failed=0；c22完整回答/logits逐位相同、baseline=restored、双rank审计归零。B8两轮各8请求，4/8token，按choice index对齐。独立复核重建module/quant观测证明并验证全部封存文件SHA。

[复核JSON](ca63-regression-r1-independent-review.json) · [取件回执](ca63-regression-r1-receipt.json)。
