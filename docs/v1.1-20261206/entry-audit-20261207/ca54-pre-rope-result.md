# ca54：C15 四项独立复核通过

窗口 ca54-pre-rope-w45，991.369 秒。四项为 int4/fp8_coarse × token_pre/head_pre。每项 16 组请求的基线、故障、恢复回答及完整 logits 与 c22 原件逐位一致；实际故障有效，标准 clean 后双 rank 审计归零。两个 rank 每项各 16 个目标，applied=1488、consumed=1232、failed=0；差额是新请求 prefill 直接读取当步 K/V，不把它算成 decode 缓存读取。

inject 4.136–4.206 秒，clean 0.709–0.719 秒。真实 C15 私有参考、量化、writer 与 C16/C17/C18/C20 的读取和释放证明通过。日常账本每 rank 仅保留最近 256 条，丢弃 1232 条，不能称完整逐区域归档或 L3。全部 16 组输出恢复仍逐位核对。

- 累计 A2 故障及恢复独立通过：57/65。
- 本窗口部署绑定：9/38；可开启：14/65。窗口已停止，此刻无该部署在运行。
- 源码清单：ce73d015125a310612a9bf5ff265197fecef2c79598b58e0ccfbafab208fdc83。
- 原件归档：63648e4f09fb2252c06ac469da155da8cbf6d4129b3f38ffb1e370113c2558de，8,290,122 字节。
- 原件清单：1ee15285800a5e14d43781035118377e91b05b0ec7aa09c751d273660d369d6a。
- 独立复核：ca54-pre-rope-independent-review.json，使用 ca54 解包源码与固定基线 wheel 复算，未使用正在开发的 ca55 代码。

C11 与 C21 的既有阻塞不变；Native 四项接着处理。rc1、发布标签与 LATEST 未改。
