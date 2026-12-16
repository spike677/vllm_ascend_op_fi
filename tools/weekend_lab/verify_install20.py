"""Offline installation cycle. No source tree on the target interpreter's paths."""
from pathlib import Path
import hashlib
import json
import os
import subprocess as sp
import sys
import tempfile
from zipfile import ZipFile

from q4_preflight19 import O, check, sha, read
from q4_compare19 import pack

VERIFY = """
import hashlib,importlib.metadata as md,json,sys,os
from pathlib import Path
from zipfile import ZipFile
root=Path(sys.prefix).resolve()
assert not os.getenv('PYTHONPATH')
assert not any('editable' in s for s in sys.path)
local=Path(md.distribution('demoncatpfi').locate_file('')).resolve()
assert local.is_relative_to(root)
with ZipFile(sys.argv[1]) as z:
    hashes={p:hashlib.sha256(z.read(p)).hexdigest() for p in z.namelist() if p.endswith('.py')}
for p,h in hashes.items():
    assert hashlib.sha256((local/p).read_bytes()).hexdigest()==h,p
if sys.argv[2]=='new':
    from dcatpfi_tools.service_install import installed_files
    from dcatpfi_tools import service_api,b3_registry
    from dcatpfi_tools import service_native, service_socket
    plugin, = md.entry_points(group='vllm.general_plugins',name='dcatpfi_service')
    assert plugin.load() is service_native.register
    assert service_native.Middleware.__module__==service_native.__name__
    assert service_socket.LocalControl.__module__==service_socket.__name__
    plugin.load()()
    assert service_native._registered is None
    from fault_injection.b3 import service_catalogue
    facts=installed_files()
    assert all(hashes[k]==v for k,v in facts['loaded'].items())
    assert not any((local/p).exists() for p in ['tools','engineering_closure','experiments','reference_host',
        'dcatpfi_tools/position_admin.py','dcatpfi_tools/registry.py','dcatpfi_tools/product.py'])
    print(json.dumps(dict(files=len(hashes),loaded=facts['loaded'],sha256=facts['sha256'])))
else:
    print(json.dumps(dict(files=len(hashes),version=md.version('demoncatpfi'))))
"""


def save_report(filename,result):
    data=pack(result)
    if filename.exists():
        check(filename.read_bytes()==data,'PRESERVE_ORIGINAL')
    else:
        with filename.open('xb') as out:
            out.write(data)


def archive_report(folder,dest):
    """Always derive the tested report from this exact build directory."""
    build=read(folder/'build.json')
    report=read(folder.with_name(folder.name+'-tested.json'))
    check(all(report.get(k)==v for k,v in build.items()) and
          sha((folder/build['wheel']).read_bytes())==build['sha256'] and
          report['fresh']['files']==build['verified_sources'],'MIXED_INSTALLATION_REPORT')
    save_report(dest,report)


def main(folder):
    result=read(folder/'build.json')
    wheel=folder/result['wheel']
    check(sha(wheel.read_bytes())==result['sha256'],'WHEEL')
    env={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','DCAT','PIP_'))}
    env.update(PYTHONUTF8='1',PYTHONNOUSERSITE='1',PIP_DISABLE_PIP_VERSION_CHECK='1',PIP_NO_INDEX='1')
    work=Path(tempfile.mkdtemp(prefix='service20-', dir=folder.parent)).resolve()
    exe=work/('venv/Scripts/python.exe' if os.name=='nt' else 'venv/bin/python')
    def run(*argv,code=0):
        p=sp.run([str(x) for x in argv],env=env,cwd=work,capture_output=True,timeout=150)
        if p.returncode!=code:
            raise RuntimeError(repr(argv[:3])+str(p.returncode)+' '+(p.stdout+p.stderr).decode('utf8','replace')[-1150:])
        return p.stdout.decode('utf8','replace')
    def pip(*cmd):
        run(sys.executable,'-I','-B','-m','pip','--python',exe,*cmd)
    def install(*args):
        pip('install','--no-deps','--no-compile','--no-index','--no-cache-dir',*args)
    def verify(artifact,kind='new'):
        return json.loads(run(exe,'-I','-B','-c',VERIFY,artifact,kind))
    def entry(k):
        return exe.with_name(k+('.exe' if os.name=='nt' else ''))
    def cli():
        run(entry('dcat'),'--help')
        run(entry('dcatpfi-registry'),'--help')
        check(entry('dcatpfi-service').is_file(),'SERVICE_LAUNCHER')
        run(entry('dcatpfi-registry'),'enable','unknown',code=4)
    run(sys.executable,'-I','-B','-m','venv','--without-pip',work/'venv')
    result.update(legacy={},residue={},devices_used=False,no_pythonpath=True)
    install(wheel)
    result['fresh']=verify(wheel)
    cli()
    for model in ('q4','v41'):
        old=read(O/'upgrade19'/(model+'-baseline.json'))
        src=O/'field18'/old['name']
        check(sha(src.read_bytes())==old['sha256'],'FIELD')
        with ZipFile(src) as z:
            def stage(prefix):
                path,=[p for p in z.namelist() if Path(p).name.startswith(prefix) and p.endswith('.whl')]
                d=work/model
                d.mkdir(exist_ok=True)
                f=d/Path(path).name
                f.write_bytes(z.read(path))
                return f
            base=stage('demoncatpfi-')
            overlay=stage('dcatpfi_b3_candidate-')
        pip('uninstall','-y','demoncatpfi')
        install(base)
        result['legacy'][model]=dict(rollback=verify(base,'old'),sha=sha(base.read_bytes()))
        install('--upgrade',wheel)
        check(verify(wheel)==result['fresh'],'UPGRADE')
        cli()
        install(overlay)
        msg=run(exe,'-I','-B','-c',"""from dcatpfi_tools.service_install import check_owners
try:check_owners()
except ValueError as e:print(e)
""").strip()
        check(msg=='SERVICE_OVERLAY_PRESENT','RESIDUE')
        result['residue'][model]=dict(reason=msg,sha=sha(overlay.read_bytes()),entries={})
        for tool,cmd in (('dcatpfi-registry','list'),('dcat','list fault')):
            p=sp.run([entry(tool),cmd],env=env,cwd=work,capture_output=True,timeout=150)
            check(p.returncode==4 and p.stderr.strip()==b'SERVICE_OVERLAY_PRESENT'
                  and not p.stdout,'RESIDUE_ENTRY:'+tool+':'+repr(p.stderr[-250:]))
            result['residue'][model]['entries'][tool]=dict(
                exit=p.returncode,reason=p.stderr.strip().decode())
        pip('uninstall','-y','dcatpfi-b3-candidate')
        install('--force-reinstall',wheel)
        check(verify(wheel)==result['fresh'],'RECOVERY')
        cli()
    save_report(folder.with_name(folder.name+'-tested.json'),result)
    print(result['sha256'],result['fresh']['files'],result['residue'])


if __name__=='__main__':
    main(Path(sys.argv[1]).resolve())
