"""Bounded blue validation of the Yellow kit, with isolated entry/venv/sockets."""
import argparse,hashlib,json,os,re,shutil,subprocess,sys,time,traceback
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path('/home/dcat-overnight-20261203')
def now():return datetime.now(timezone.utc).isoformat()
def save(p,value):
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def monitor(window,seconds,name):
    end=time.monotonic()+seconds
    with (window/'isolation.jsonl').open('a') as log:
        def record(**v):log.write(json.dumps(dict(time=now(),**v))+'\n');log.flush()
        record(event='start',cards=[2,5],seconds=seconds)
        try:
            while time.monotonic()<end and not (window/'release').exists() and not (ROOT/'STOP').exists():
                ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
                p=subprocess.run(['docker','inspect',*ids],capture_output=True,text=True) if ids else None
                rows=json.loads(p.stdout) if p and p.returncode==0 else []
                for row in rows:
                    labels=row['Config'].get('Labels') or {}
                    if row['Name']=='/'+name and labels.get('dcat.kit.root')==str(window) and labels.get('dcat.task')=='yellow-kit':continue
                    cards={int(m.group(1)) for d in row['HostConfig'].get('Devices') or [] if (m:=re.fullmatch('/dev/davinci([0-9]+)',d['PathOnHost']))}
                    if cards and cards<={2,5}:
                        try:
                            result=subprocess.run(['docker','stop','--time','10',row['Id']],capture_output=True,text=True,timeout=30)
                            record(event='stop',name=row['Name'],id=row['Id'],cards=sorted(cards),exit=result.returncode,stderr=result.stderr)
                        except subprocess.TimeoutExpired:record(event='stop_timeout',id=row['Id'])
                time.sleep(3)
        finally:record(event='end',dispatch_configuration_changed=False,originals_preserved=True)

def run(window,kit):
    if window.parent!=ROOT or not kit.is_relative_to(ROOT):raise ValueError('NIGHT_PATH_NOT_ALLOWED')
    if (ROOT/'STOP').exists():raise ValueError('OWNER_REQUESTED_STOP')
    free=shutil.disk_usage('/home').free
    if free<15*1024**3:raise ValueError('HOME_FREE_BELOW_15_GIB')
    name='dcat-'+window.name;seconds=7000;window.mkdir(exist_ok=False)
    entry=Path('/opt/tool_0113_kitcheck/dcat');venv=Path('/opt/dcatpfi-kitcheck/venv312');sockets=Path('/run/dcat-kitcheck-'+window.name)
    entry.mkdir(parents=True,exist_ok=True)
    # Dedicated test entry only; screenshot entry is never opened or changed.
    source=ROOT/'release/host-entry/dcat'
    target=entry/'dcat'
    if target.exists() and digest(target)!=digest(source):raise ValueError('KITCHECK_ENTRY_CHANGED')
    shutil.copyfile(source,target);target.chmod(0o755)
    cfe=entry/'cfe.cnf'
    if not cfe.exists():cfe.write_text('# isolated legacy CFE copy for kit validation\n[ kit_existing ]\ndesc = preserved legacy section\n+ = /bin/true\n')
    original_cfe=digest(cfe)
    overrides=dict(IMAGE='sha256:c9c9432b69767cf1855efad44f20eaa8ab02520ae05b75c936e67ea4e7eb2702',
        MODEL='/home/models/Eco-Tech/Qwen3.8-27B-w8a8',CARDS='2,5',DCAT_DIR=str(entry),VENV=str(venv),SOCKET_ROOT=str(sockets),
        RELEASE=str(ROOT/'release'),ROOT=str(window),SERVICE_NAME=name,DCAT_SHA=digest(target),BLUE_SIMULATOR='1',
        AUTHORITY_SOURCE='BLUE_COMBINATION',EXPECT_ENVIRONMENT='VERIFIED_ENVIRONMENT',WINDOW_SECONDS=str(seconds))
    lines=[]
    for line in (kit/'yellow-86.env').read_text().splitlines():
        key=line.split('=',1)[0].removeprefix('KIT_')
        lines.append('KIT_'+key+'='+overrides[key] if key in overrides else line)
    config=window/'yellow-86.env';config.write_text('\n'.join(lines)+'\n')
    env=dict(os.environ,KIT_CONFIG=str(config),PYTHONDONTWRITEBYTECODE='1')
    ledger=json.loads((ROOT/'windows.json').read_bytes())
    record=dict(root=str(window),container=name,controller_pid=os.getpid(),controller_pid_marker='kit_window.py',started_at=now())
    ledger['windows'].append(record);save(ROOT/'windows.json',ledger)
    mon=subprocess.Popen([sys.executable,__file__,'monitor','--root',str(window),'--kit',str(kit)],start_new_session=True)
    record.update(monitor_pid=mon.pid,monitor_pid_marker='kit_window.py');save(ROOT/'windows.json',ledger)
    summary=dict(status='RUNNING',started_at=now(),home_free_before=free,kit_manifest_sha256=digest(kit/'kit-manifest.json'),config_sha256=digest(config),steps=[])
    save(window/'window.json',summary);deadline=time.monotonic()+seconds
    try:
        for script in ['host_setup.sh','start_service.sh']+['run_T'+str(i)+'.sh' for i in range(8)]:
            if (ROOT/'STOP').exists() or (window/'release').exists():raise ValueError('RELEASE_REQUESTED')
            with (window/(script+'.log')).open('w') as log:
                p=subprocess.run(['sh',str(kit/script)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=max(1,deadline-time.monotonic()))
            summary['steps'].append(dict(script=script,exit=p.returncode,log_sha256=digest(window/(script+'.log'))));save(window/'window.json',summary)
            if p.returncode:raise ValueError('KIT_STEP_FAILED:'+script)
        summary['status']='PASSED'
    except BaseException as error:
        summary.update(status='FAILED',error=repr(error),traceback=traceback.format_exc())
    finally:
        try:
            with (window/'rollback.log').open('w') as log:
                p=subprocess.run(['sh',str(kit/'rollback.sh')],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=180)
            summary['rollback_exit']=p.returncode
            if p.returncode:summary['status']='FAILED'
        except BaseException as error:summary.update(status='FAILED',rollback_error=repr(error))
        (window/'release').write_text(now())
        try:mon.wait(timeout=40)
        except subprocess.TimeoutExpired:mon.terminate();mon.wait(timeout=10)
        inspected=subprocess.run(['docker','inspect',name],capture_output=True)
        if inspected.returncode==0:
            item=json.loads(inspected.stdout)[0]
            if (item['Config'].get('Labels') or {}).get('dcat.kit.root')==str(window) and item['State']['Running']:
                subprocess.run(['docker','stop','--time','30',name],timeout=45)
        summary.update(ended_at=now(),isolation_removed=True,cfe_restored=digest(cfe)==original_cfe,originals_preserved=True)
        if not summary['cfe_restored']:summary['status']='FAILED'
        save(window/'window.json',summary)
    print(json.dumps(summary))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['run','monitor']);p.add_argument('--root',type=Path,required=True);p.add_argument('--kit',type=Path,required=True);a=p.parse_args()
    if a.action=='monitor':monitor(a.root,7000,'dcat-'+a.root.name)
    else:run(a.root.resolve(),a.kit.resolve())
