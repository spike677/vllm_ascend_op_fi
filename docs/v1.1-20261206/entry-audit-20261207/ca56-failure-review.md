# ca56 第26行注入前拒绝

窗口已关闭，未 inject，双 rank 审计归零；耗时445.371秒。

NATIVE26_ACTUAL_TOKEN_ROWS 来自校验器错误使用 execute_model 入口处尚未填充的 InputBatch。原件显示首帧 scheduler=23，入口请求行为空；同帧实际 attention compute 的请求ID、逆映射和 num_actual_tokens=23 均一致。两个rank各64条 FIA/norm 关联，16层私有 Native ABI 往返均已恢复。

修复1：保留 scheduler notice，改为和同帧同层实际 compute 边界的请求行、逆映射和 actual_tokens 严格对照。缺失、错误ID、错误逆映射仍拒绝。修复后的离线重审通过（ca56-baseline-reanalysis.json），不计为故障验收，必须新候选实测。

原件归档 SHA256：34eb437bde02e2a26adc7a618f2529c89a268ffa02a74f98584f602e850c88f2
原件清单 SHA256：29a8ca65f13d752515148a98dea2339dfdc9f80393e6fc99eeea619c167309db
