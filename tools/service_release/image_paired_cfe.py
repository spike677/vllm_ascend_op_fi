"""Check the installed console-script owners and no-argument CFE in a CPU-only image."""
from pathlib import Path
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile


def require(ok,error):
    if not ok:
        raise ValueError('IMAGE_PAIRED_'+error)


def main():
    here=Path(__file__).resolve().parent
    require(sys.flags.isolated and not os.environ.get('PYTHONPATH')
            and not any(Path('/dev').glob('davinci*')) and not any(
                k.startswith('DCAT_') and v for k,v in os.environ.items()),'ISOLATION')
    from dcatpfi_tools.service_install import check_owners,installed_files
    dist=check_owners()
    info=installed_files()
    reference=json.loads((here/'reference.json').read_bytes())
    require(info['sha256']==reference['implementation'] and
            all(not (here/k).exists() for k in ('dcatpfi_tools','demoncat','fault_injection')),
            'PRODUCT')
    scripts={}
    for program in ('dcat','dcatpfi-registry'):
        path=Path(shutil.which(program))
        files=[x for x in dist.files or () if x.name==program and Path(x.locate()).resolve()==path]
        digest=hashlib.sha256(path.read_bytes())
        require(len(files)==1 and path.is_absolute() and not path.is_symlink()
                and files[0].hash.mode=='sha256' and files[0].hash.value==base64.urlsafe_b64encode(
                    digest.digest()).decode().rstrip('='),'SCRIPT')
        scripts[program]=dict(path=str(path),sha256=digest.hexdigest())
    # Separate opt-in profiles in fresh utility processes. No change to a running service.
    sys.path.append(str(here))
    from tools.service_validation.paired_commands import actions
    runs=[]
    with tempfile.TemporaryDirectory() as root:
        for task,t in sorted(reference['profiles'].items()):
            env=dict(os.environ,DCAT_SERVICE_PROFILE='q4',DCAT_DEDICATED_DP='isolated-q4-2x2',
                     DCAT_DEDICATED_TASK=task)
            if 'layers' in t:
                env['DCAT_DP_WEIGHT_LAYERS']=t['layers']
            if 'recovery' in t:
                env['DCAT_DEDICATED_RECOVERY']=t['recovery']
            folder=Path(root)/task
            argv=['dcatpfi-registry','export-cfe','--paired-field','--output',task]
            z=subprocess.run(argv,env=env,cwd=root,check=True,timeout=120,
                             stdin=subprocess.DEVNULL,stdout=subprocess.PIPE)
            header=json.loads(z.stdout)
            raw=(folder/'paired.cfe').read_bytes()
            record=(folder/'commands.json').read_bytes()
            doc=json.loads(record)
            require(doc['implementation']==reference['implementation'] and doc['task']==header['task']==task
                    and doc['version']==dist.version and header['recipes']==len(doc['commands'])
                    and t['commands_sha256']==hashlib.sha256(record).hexdigest()
                    and t['cfe_sha256']==doc['cfe_sha256']==header['cfe_sha256']==hashlib.sha256(raw).hexdigest()
                    and not any(doc[k] for k in ('control_enabled','field_elf_proven','qualification_granted')),
                    'EXPORT')
            parsed=actions(raw,doc['commands'])
            runs.append(dict(task=task,argv=argv,exit=z.returncode,recipes=len(parsed),
                             actions=sum(map(len,parsed.values())),cfe_sha256=t['cfe_sha256'],
                             commands_sha256=t['commands_sha256']))
    require(runs and not any(Path('/dev').glob('davinci*')),'INCOMPLETE')
    return dict(installation=info['sha256'],version=dist.version,script_owners=scripts,runs=runs,
                wheel=reference['wheel'],devices_used=False,elf_executed=False,service_started=False,
                qualification_granted=False)


if __name__=='__main__':
    print('PAIRED_COMMANDS '+json.dumps(main(),sort_keys=True,allow_nan=False))
