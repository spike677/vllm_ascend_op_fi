"""Display and execute one legacy dcat command with an explicit frontend label."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def command_args(command, *, binary=None, cfe=None):
    if binary:
        if not Path(binary).is_absolute() or not Path(binary).is_file():
            raise ValueError('YELLOW_DCAt_BINARY_ABSOLUTE_FILE_REQUIRED')
        return '黄区旧版 dcat（应为已打补丁版本）', [str(Path(binary)), command]
    if not cfe or not Path(cfe).is_file():
        raise ValueError('BLUE_COMPAT_CFE_REQUIRED')
    return '蓝区兼容参考层 dcat-compat；不是黄区 ELF', [sys.executable,'-m','dcatpfi_tools.dcat_compat',command,'--cfe',str(cfe)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command')
    p.add_argument('--yellow-binary');p.add_argument('--compat-cfe')
    a=p.parse_args(argv)
    if bool(a.yellow_binary)==bool(a.compat_cfe):p.error('select exactly one frontend')
    label,args=command_args(a.command,binary=a.yellow_binary,cfe=a.compat_cfe)
    print(label,flush=True);print('dcat '+json.dumps(a.command,ensure_ascii=False),flush=True)
    return subprocess.run(args).returncode


if __name__=='__main__':raise SystemExit(main())
