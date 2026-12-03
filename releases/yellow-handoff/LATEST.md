# 黄区交接：READY

P5-B.1套件T0–T7与回滚已在蓝区通过；新增观察边界见末尾补充说明。

- status：READY
- version：P5-B.1
- tag：blue-q38-a2-v1-p5-b1-20261203-r1
- commit：115731cc790085eed480838eef9117f517109a3d
- zip_path：releases/blue-q38-a2-v1-p5-b1-20261203.zip
- zip_sha256：ad60f0ae93a563ac8e83294d10808dbd167a11dbb9caa63431508e65b0aec26c
- kit_path：releases/yellow-handoff/p5-b1/yellow-kit.zip
- kit_sha256：f10dfa70930dcc75e99fb83c4a4088e7f9c721bfdc4514d337fe48f0aa725e02
- plan_path：releases/yellow-handoff/p5-b1/yellow-plan.md
- updated_at：2026-12-03T22:08:15.917671+00:00

主包、冻结截图及产品wheel未改；套件蓝区A2的T0至T7、回滚及独立复核通过。
先核对主包和套件SHA，再按yellow-plan.md执行。蓝区使用模拟dcat，黄区ELF仍按自己的T0至T10验证。
本次文本profile为36项可用、13项明确不适用；详见p5-b1/kit-validation.md。
CANN同镜像原字节只读挂回，详见p5-b1/overlay-runtime-note.md。
截图服务尚未启动；明早启动前仍需冻结SHA复核。B.2候选未发布。
READY后的视觉技术身份阻塞、范围观察及V2开发证据见p5-b1/post-ready-night-notes-20261204.md；冻结包未改。
