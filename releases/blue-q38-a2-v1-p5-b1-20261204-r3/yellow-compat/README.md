# r3 套件兼容更新

黄区当前T1–T7继续用r2，本文件不要求中途切换。决定切换r3时，保留现场已修正的启动与配置，按此kit_tests.py迁移T1–T7的读取部分；宿主venv必须先安装r3 wheel。原kit.py会保留stdout/stderr/exit，测试改从stdout最后一行JSON_FILE=绝对路径读取完整JSON。文件与操作同次生成，不再重复执行获取详情。返回码和dcat命令格式不变。显示未知rank不代表零；原件未完整保存时测试拒绝。

T1/T6的ELF语法层拒绝（未知名称/多余参数）仍按ELF退出码审查，不能要求未调用registry的黄区ELF产生JSON_FILE。蓝区模拟入口对自己的拒绝会保存JSON。T2解析原件中的session字段；T3–T5/7原恢复、效果和原始大小检查不变。

现场r2采用显式部署手册而非旧r1自动启动器时，不要恢复旧kit_extension.py/kit_service.py。可直接将当前T1–T7对stdout做json.loads的位置改为read_saved_output，或使用：

```sh
python read_operation.py inject.stdout --expected-exit 0 --output inject.saved.json
```

再对inject.saved.json按原字段审查。该工具不发RPC，不会重做注入。随附kit_tests.py是既有T表的读取迁移参考，不能替换现场已经修正的启动和配置逻辑；49项或当前profile的范围判断保留现场原契约。
