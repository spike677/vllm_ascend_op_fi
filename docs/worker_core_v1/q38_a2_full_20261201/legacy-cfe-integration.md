# 旧版 CFE 接入（2026-12-03 更正）

参考基线是黄区 `.87` 的旧版集成构建 V100R001C20，SHA256
`669d6dd83e00440c9d7b09bf663215d9c7666cbddd9c7fa48aa48369d946be73`。
以黄区更正原文中的完整 SHA 为校验依据；不使用 `.86` 新版开源 dcat 作判据。

黄区首次使用 vLLM 0.26 容器。实际加载的 CANN、torch、源码、Native ABI 和模型身份仍须逐项检查；CANN 9.2.1 高于 9.1.0 不代表二进制兼容。0.30 的适配在 v1 之后。

## Python 和 PATH

保留 wheel 的 Python >=3.10 要求。以下命令在部署方选定的独立目录执行，Python 3.12 仅为例子：

```sh
python3.12 -m venv /opt/dcatpfi-python
/opt/dcatpfi-python/bin/python -m pip install --no-index --force-reinstall /可信交付/wheels/*.whl
mkdir -p /opt/dcatpfi-bin
cat > /opt/dcatpfi-bin/dcatpfi-registry <<'SH'
#!/bin/sh
exec /opt/dcatpfi-python/bin/python -m dcatpfi_tools.registry "$@"
SH
chmod 755 /opt/dcatpfi-bin/dcatpfi-registry
export PATH=/opt/dcatpfi-bin:$PATH
command -v dcatpfi-registry
dcatpfi-registry --help
```

宿主启动环境也必须继承 PATH。包装脚本将 execvp 和 system 调用固定到同一个隔离解释器；不要只依靠交互终端的 activate。依赖预先在该环境中安装，不把另一份源码目录加入 PYTHONPATH。

## 合并 CFE

旧版 dcat 切换到可执行文件所在目录读取 `cfe.cnf`。保留现有文件，先生成新文件并核对 SHA，再由黄区按本地发布流程替换；工具本身不覆盖任何文件。

```sh
/opt/dcatpfi-python/bin/python tools/merge_cfe.py --existing /opt/dcat/cfe.cnf --addition /可信交付/registration/registered.cfe --check
/opt/dcatpfi-python/bin/python tools/merge_cfe.py --existing /opt/dcat/cfe.cnf --addition /可信交付/registration/registered.cfe --output /opt/dcat/cfe.merged.cnf
```

原文件作为完整字节前缀保留，section 或 mechanism 冲突直接拒绝，不自动改名，不静默更新旧 section。需要升级已有蓝区 section 时，由黄区明确准备经过审查的基础配置后再合并。

## 黄区 cfed.cpp 接入事项

这些改动由黄区完成，蓝区不修改黄区实现：

- 必填 `$变量$` 先取用户参数，再取 section 字段；缺失返回 2。
- 可选 `#变量#` 同样取 section 字段；缺失删除，不额外产生 `""` 参数。
- `show/inject/query/clean <机制>` 携带额外参数时直接返回 2。
- 未知机制的历史 101 映射成 4；system 返回值先按进程退出状态解码，再统一映射 0/2/4/5。
- 保留 `.87` 的 registry 命令桥接，不使用旧 print_list 代替 registry 会话目录。
- 模板只允许 dcatpfi-registry，其他程序返回 5。

依据：负责人转交的《P5-A旧版CFE基线更正_原文》，不是蓝区对黄区补丁的完成声明。

## 命令与参考结果

```sh
export DCAT_L3=/可信交付/registration/l3.json
export DCAT_SOCKET=/可信宿主/session.sock
/opt/dcat/dcat "list fault"
/opt/dcat/dcat "show 18.api_half"
/opt/dcat/dcat "inject 18.api_half"
/opt/dcat/dcat "query 18.api_half"
/opt/dcat/dcat "clean 18.api_half"
```

49 项逐项命令见最终包的 commands-49.md，CPU 参考矩阵见 legacy-dcat-test-matrix.json/md。参考矩阵实际调用蓝区 dcat-compat 和 registry，传输由 CPU 会话夹具提供，不代表黄区 ELF 或实际注入通过。有真实服务时，应以 patched 旧版 ELF 为优先；使用 dcat-compat 演示时在截图注明“蓝区兼容参考层”。

未验证环境支持在隔离分支开发，尚未交付前不能宣称旧 P5-B wheel 已有该功能。最终交付索引必须明确该功能在 P5-B 还是 P5-B.1；不能用测试专用登记替换正式登记。正式资格仍仅限交付清单中的 910B4 / CANN 9.1 / vLLM 0.26 精确组合。
