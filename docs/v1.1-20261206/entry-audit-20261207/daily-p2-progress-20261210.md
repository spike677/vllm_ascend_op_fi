# P2 逐项进度（自动生成）

截至 2026-12-10T06:15:43.925256+00:00。控制器通过与独立复核分开；空缺指标不记为零。

当前窗口：dcat-daily-w04 / 026 / PASSED。下表按完成项列出，尚未完成的项不计通过。

| 窗口 | 名字 | 执行记录 | 回答变化 | inject/clean 秒 | ΔNLL | PPL 比值 | 测量状态 |
|---|---|---|---|---:|---:|---:|---|
| w01 | activation.swiglu_precision | INDEPENDENTLY_PASSED | True | 5.163/2.178 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | mlp.contribution_loss | INDEPENDENTLY_PASSED | True | 5.258/2.064 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | norm.output_gain | INDEPENDENTLY_PASSED | True | 5.658/2.243 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | projection.nonfinite | INDEPENDENTLY_PASSED | True | 4.737/1.861 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | norm.variance_over | INDEPENDENTLY_PASSED | True | 5.413/2.304 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | norm.variance_under | INDEPENDENTLY_PASSED | True | 5.842/2.303 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.bitflip_sign | INDEPENDENTLY_PASSED | True | 7.117/2.667 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.bitflip_exponent | INDEPENDENTLY_PASSED | True | 7.043/2.459 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.zero | INDEPENDENTLY_PASSED | True | 6.881/2.838 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.random | INDEPENDENTLY_PASSED | True | 7.431/2.708 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.precision | INDEPENDENTLY_PASSED | True | 7.619/2.906 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.nan | INDEPENDENTLY_PASSED | True | 7.226/2.513 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | activation.inf | INDEPENDENTLY_PASSED | True | 7.022/2.533 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | projection.input_attenuation | INDEPENDENTLY_PASSED | True | 7.832/2.626 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.scale_overestimate | INDEPENDENTLY_PASSED | True | 7.226/2.644 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.activation_requant | INDEPENDENTLY_PASSED | True | 8.493/2.990 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.saturation | INDEPENDENTLY_PASSED | True | 8.943/3.115 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.requant_path | INDEPENDENTLY_PASSED | True | 7.673/2.601 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.scale_transfer_corruption | INDEPENDENTLY_PASSED | True | 7.231/2.541 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.rounding_bias | INDEPENDENTLY_PASSED | True | 8.710/3.149 | 待测 | 待测 | PENDING_VALIDATION4 |
| w01 | quant.batch_scale_crowding | INDEPENDENTLY_PASSED | True | 12.605/4.022 | 待测 | 待测 | PENDING_VALIDATION4 |
| w02 | activation.swiglu_precision | INDEPENDENTLY_PASSED | True | 6.008/2.437 | 0.0005960461746936248 | 1.000596223845513 | RESTORED |
| w02 | norm.output_gain | INDEPENDENTLY_PASSED | True | 6.227/2.567 | 14.742809119210852 | 2527671.596116616 | RESTORED |
| w02 | norm.variance_over | INDEPENDENTLY_PASSED | True | 6.139/2.604 | 16.54698710934117 | 15355543.537988402 | RESTORED |
| w02 | norm.variance_under | INDEPENDENTLY_PASSED | True | 6.511/2.670 | 15.758857810700333 | 6982082.695669266 | RESTORED |
| w02 | projection.input_attenuation | INDEPENDENTLY_PASSED | True | 7.974/2.954 | 7.077882248908132 | 1185.455358944388 | RESTORED |
| w02 | quant.scale_overestimate | INDEPENDENTLY_PASSED | True | 8.102/2.955 | 14.89896895363912 | 2954881.0483278236 | RESTORED |
| w02 | quant.activation_requant | INDEPENDENTLY_PASSED | True | 9.436/3.443 | 13.958440950986864 | 1153649.4968166896 | RESTORED |
| w02 | quant.saturation | INDEPENDENTLY_PASSED | True | 10.234/3.512 | 9.683118080212163 | 16044.44688492527 | RESTORED |
| w02 | quant.requant_path | INDEPENDENTLY_PASSED | True | 8.769/3.006 | 8.73035569319656 | 6187.928723954788 | RESTORED |
| w02 | quant.scale_transfer_corruption | INDEPENDENTLY_PASSED | True | 8.578/3.097 | 7.077882248908132 | 1185.455358944388 | RESTORED |
| w02 | quant.rounding_bias | INDEPENDENTLY_PASSED | True | 9.452/3.570 | 14.451257962733358 | 1888433.0379963524 | RESTORED |
| w03 | mlp.contribution_loss | INDEPENDENTLY_PASSED | True | 5.791/2.501 | 8.251659075983396 | 3833.981414261556 | RESTORED |
| w03 | activation.bitflip_sign | INDEPENDENTLY_PASSED | True | 7.794/3.058 | -5.4691803583104784e-05 | 0.9999453096919864 | RESTORED |
| w03 | activation.zero | INDEPENDENTLY_PASSED | True | 7.996/3.087 | 12.400777813724346 | 242990.54539453748 | RESTORED |
| w03 | activation.random | INDEPENDENTLY_PASSED | True | 8.623/3.288 | 14.618469495326131 | 2232135.9169632564 | RESTORED |
| w03 | activation.precision | INDEPENDENTLY_PASSED | True | 8.389/3.236 | 14.161847805096196 | 1413879.3621822656 | RESTORED |
| w03 | projection.input_attenuation | INDEPENDENTLY_PASSED | True | 8.020/3.036 | 7.077882248908132 | 1185.455358944388 | RESTORED |
| w03 | quant.scale_overestimate | INDEPENDENTLY_PASSED | True | 8.235/2.990 | 14.89896895363912 | 2954881.0483278236 | RESTORED |
| w03 | quant.activation_requant | INDEPENDENTLY_PASSED | True | 9.464/3.425 | 13.958440950986864 | 1153649.4968166896 | RESTORED |
| w03 | quant.saturation | INDEPENDENTLY_PASSED | True | 10.315/3.513 | 9.683118080212163 | 16044.44688492527 | RESTORED |
| w03 | quant.requant_path | INDEPENDENTLY_PASSED | True | 8.915/3.021 | 8.73035569319656 | 6187.928723954788 | RESTORED |
| w03 | quant.scale_transfer_corruption | INDEPENDENTLY_PASSED | True | 8.506/2.956 | 7.077882248908132 | 1185.455358944388 | RESTORED |
| w03 | quant.rounding_bias | INDEPENDENTLY_PASSED | True | 9.692/3.612 | 14.451257962733358 | 1888433.0379963524 | RESTORED |
| w03 | quant.batch_scale_crowding | INDEPENDENTLY_PASSED | True | 13.339/4.408 | 10.351623618805801 | 31307.833563391017 | RESTORED |
| w04 | projection.nonfinite | INDEPENDENTLY_PASSED | True | 5.309/2.253 | 未定义 | 未定义 | RESTORED |
| w04 | activation.bitflip_exponent | INDEPENDENTLY_PASSED | True | 7.394/2.891 | 未定义 | 未定义 | RESTORED |
| w04 | activation.nan | INDEPENDENTLY_PASSED | True | 7.824/2.851 | 未定义 | 未定义 | RESTORED |
| w04 | activation.inf | INDEPENDENTLY_PASSED | True | 7.729/2.865 | 未定义 | 未定义 | RESTORED |

## 失败项（不计通过）

| 窗口 | 名字 | 首次错误 | clean 返回码 | 恢复已证明 |
|---|---|---|---:|---|
| w02 | mlp.contribution_loss | AssertionError: | 0 | True |
| w02 | projection.nonfinite | AssertionError: | 0 | True |
| w02 | activation.bitflip_sign | AssertionError: | 0 | True |
| w02 | activation.bitflip_exponent | AssertionError: | 0 | True |
| w02 | activation.zero | AssertionError: | 0 | True |
| w02 | activation.random | AssertionError: | 0 | True |
| w02 | activation.precision | AssertionError: | 0 | True |
| w02 | activation.nan | AssertionError: | 0 | True |
| w02 | activation.inf | AssertionError: | 0 | True |
| w02 | quant.batch_scale_crowding | ValueError:B3_EFFECT_ACTUAL_B8_NOT_OBSERVED | 0 | True |
| w03 | projection.nonfinite | HTTPError:HTTP Error 500: Internal Server Error | 0 | True |
| w03 | activation.bitflip_exponent | HTTPError:HTTP Error 500: Internal Server Error | 0 | True |
| w03 | activation.nan | HTTPError:HTTP Error 500: Internal Server Error | 0 | True |
| w03 | activation.inf | HTTPError:HTTP Error 500: Internal Server Error | 0 | True |

## 窗口收尾复核

逐项数值恢复通过不代替窗口服务恢复检查。原始错误留在复核回执中。

| 窗口 | 独立复核状态 | 收尾完成 | 服务恢复异常数 | 回执 SHA256 |
|---|---|---|---:|---|
| w01 | PASSED | None | 0 | ffd0b5418d934c71980c455c7afac9adefa4cfc19cde943fcd46b38b0adbaab1 |
| w02 | REVIEWED_WITH_TEARDOWN_FAILURES | False | 2 | 2e99cbc5b40c19fb4c3bd4865ab6597c476e2263057481585eaf44597eff2fc6 |
| w03 | REVIEWED_WITH_TEARDOWN_FAILURES | False | 1 | 4b49429792b32119086ab49060aa82650afcac2f5ed9f5b8845fcd1ade7796ef |
| w04 | PASSED | True | 0 | 0e9f20d26e5b4397a92d464f7cc48c82b414593e5c0ded9dc172221624600adf |
