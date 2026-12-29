"""The existing guarded TP2 window with two additional read-only observation mounts."""
import json
from pathlib import Path
import sys
import service_window20 as window
from d032_window19 import cmd


def observed_command(device, out):
    profile=json.loads((window.HERE/'profile.json').read_bytes())
    window.require(profile==dict(model='q4',operation='dedicated-visual',protocol='qsa-readers',
                                api_count=1,exercise='qsa-main-previous-scale-tp2-v1'),'OBSERVER_TASK')
    probe='/home/batch-scale-dynamic-msprobe-20261023/python_packages/msprobe'
    deps='/home/dcat-historical-three-20261130/msprobe-deps'
    window.require(Path(probe,'pytorch/__init__.py').is_file() and Path(deps).is_dir(),'PROBE')
    args=cmd(device,out)
    start=args.index('--entrypoint')
    return args[:start]+['-v',probe+':/msprobe_packages/msprobe:ro',
                        '-v',deps+':/observerdeps:ro']+args[start:]


if __name__=='__main__':
    window.require(sys.argv[1] in ('precheck','device'),'COMMAND')
    window.cmd=observed_command
    window.run(sys.argv[1]=='device',sys.argv[2])
