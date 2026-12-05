# c15 开发候选记录

源码清单 SHA256：`3e53f77acadeb83a6873de62efb2a8892b163ccd9e824f361280aa584eecdded`。
归档 SHA256：`f770154a53e272a640e9ae7e930a43ec45b532809743edc0b9f4226385253ef0`。
wheel SHA256：`3da7b32f70d3d6c623a634365d128c8e5d0ddda261cb0a56fab964ebc853a9a2`。

CPU 134 项通过，wheel 内 39 个实现文件逐文件 SHA 一致。相对 c14 只修改服务器队列工具：边界停止时有剩余项就记录 PAUSED_AT_ITEM_BOUNDARY，并保存已完成和剩余顺序；全部断点完成才记录 COMPLETED。补了中途停止、含失败项、全部完成和重复计划负例。产品实现文件与 c14 逐字节一致。

尚未上传，Linux 无设备安装与实机检查待做。现有 w15 实际两项均完成，记录无需更改。不打标签、不自动冻结、不切 LATEST。
