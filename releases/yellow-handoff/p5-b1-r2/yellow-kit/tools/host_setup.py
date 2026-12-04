"""Offline r2 host installation, preserving legacy CFE bytes and the deployment ELF."""
import argparse,hashlib,importlib.util,json,os,shlex,shutil,subprocess,sys
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def store(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n',encoding='utf8')
def setup(release,manifest_sha256,dcat_dir,dcat_sha256,venv,record):
    release,dcat_dir,venv,record=map(lambda p:Path(p).resolve(),(release,dcat_dir,venv,record))
    if record.exists() or venv.exists():raise ValueError('NEW_R2_RECORD_AND_VENV_REQUIRED')
    manifest=release/'manifest.json'
    if sha(manifest)!=manifest_sha256:raise ValueError('RELEASE_MANIFEST_SHA_MISMATCH')
    data=json.loads(manifest.read_bytes())
    if data.get('status')!='P5_B1_R2_VERIFIED':raise ValueError('VERIFIED_R2_RELEASE_REQUIRED')
    for item in data['files']:
        p=(release/item['path']).resolve()
        if not p.is_relative_to(release) or sha(p)!=item['sha256']:raise ValueError('RELEASE_FILE_SHA:'+item['path'])
    executable=dcat_dir/'dcat';existing=dcat_dir/'cfe.cnf';wrapper=dcat_dir/'dcatpfi-registry'
    if sha(executable)!=dcat_sha256:raise ValueError('DEPLOYMENT_DCAT_SHA_MISMATCH')
    before=existing.read_bytes();before_sha=hashlib.sha256(before).hexdigest()
    spec=importlib.util.spec_from_file_location('reviewed_merge_cfe',release/'tools/merge_cfe.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    combined,merge_report=module.merge(before,(release/'demo/registered.cfe').read_bytes())
    wheels=sorted((release/'wheels').glob('*.whl'))+sorted((release/'optional').glob('*.whl'))
    if len(wheels)!=4:raise ValueError('THREE_PRODUCT_AND_ONE_MEASUREMENT_WHEEL_REQUIRED')
    record.mkdir(parents=True,mode=0o700);backup=record/'backup';backup.mkdir(mode=0o700)
    shutil.copy2(existing,backup/'cfe.cnf')
    if wrapper.exists():shutil.copy2(wrapper,backup/'dcatpfi-registry')
    state=dict(status='INSTALLING',release=str(release),manifest_sha256=manifest_sha256,dcat_dir=str(dcat_dir),dcat_sha256=dcat_sha256,venv=str(venv),cfe_before_sha256=before_sha,wrapper_existed=wrapper.exists(),merge=merge_report)
    store(record/'state.json',state)
    def command(args):
        p=subprocess.run([str(a) for a in args],capture_output=True)
        i=len(list(record.glob('command-*.json')));stem=record/('command-'+str(i));stem.with_suffix('.stdout').write_bytes(p.stdout);stem.with_suffix('.stderr').write_bytes(p.stderr)
        store(stem.with_suffix('.json'),dict(argv=list(map(str,args)),exit_code=p.returncode,stdout_sha256=sha(stem.with_suffix('.stdout')),stderr_sha256=sha(stem.with_suffix('.stderr'))))
        if p.returncode:raise ValueError('HOST_SETUP_COMMAND_FAILED:'+str(args[0]))
    command([sys.executable,'-m','venv',venv]);python=venv/'bin/python'
    command([python,'-m','pip','install','--no-index','--no-deps','--no-compile',*wheels])
    command([python,'-m','dcatpfi_tools.registry','--help'])
    wrapper_bytes=('#!/bin/sh\nexec '+shlex.quote(str(python))+' -m dcatpfi_tools.registry "$@"\n').encode()
    if sha(existing)!=before_sha:raise ValueError('CFE_CHANGED_DURING_SETUP_PRESERVED')
    for dest,raw,mode in ((wrapper,wrapper_bytes,0o755),(existing,combined,existing.stat().st_mode & 0o777)):
        temporary=dest.with_name(dest.name+'.r2-new')
        with temporary.open('xb') as stream:stream.write(raw)
        temporary.chmod(mode);temporary.replace(dest)
    state.update(status='HOST_SETUP_PASSED_SERVICE_NOT_STARTED',cfe_after_sha256=sha(existing),wrapper_after_sha256=sha(wrapper));store(record/'state.json',state)
    return state

def rollback(record):
    record=Path(record).resolve();state=json.loads((record/'state.json').read_bytes());base=Path(state['dcat_dir']);cfe=base/'cfe.cnf';wrapper=base/'dcatpfi-registry'
    if Path('/run/dcatpfi/current/index.json').exists():raise ValueError('STOP_AND_AUDIT_OWNED_SERVICE_BEFORE_ROLLBACK')
    if sha(cfe)!=state.get('cfe_after_sha256') or sha(wrapper)!=state.get('wrapper_after_sha256'):raise ValueError('DEPLOYMENT_FILES_CHANGED_PRESERVED')
    shutil.copy2(record/'backup/cfe.cnf',cfe)
    if state['wrapper_existed']:shutil.copy2(record/'backup/dcatpfi-registry',wrapper)
    else:wrapper.unlink()
    state.update(status='ROLLED_BACK_VENV_AND_ORIGINALS_RETAINED',restored_cfe_sha256=sha(cfe));assert state['restored_cfe_sha256']==state['cfe_before_sha256'];store(record/'state.json',state);return state

if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True);s=sub.add_parser('setup');r=sub.add_parser('rollback');r.add_argument('--record',required=True)
    for n in ('release','manifest-sha256','dcat-dir','dcat-sha256','venv','record'):s.add_argument('--'+n,required=True)
    args=vars(p.parse_args());action=args.pop('action');print(json.dumps(setup(**args) if action=='setup' else rollback(**args),ensure_ascii=False))
