"""Fixed-input server executor. No diagnosis, repair, retry or qualification."""
import hashlib,json,os,shutil,signal,subprocess,sys,tarfile,time,traceback
from pathlib import Path

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load(p):return json.loads(Path(p).read_bytes())
def save(p,value):
    p=Path(p);tmp=p.with_name(p.name+'.new');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(p)
def audit(rows):
    if sorted(r.get('rank',-1) for r in rows)!=[0,1]:raise ValueError('EXACT_RANKS_REQUIRED')
    if any(r.get(k)!=0 for r in rows for k in ('leases','owners','bindings','wrappers')):raise ValueError('AUDIT_NOT_ZERO')
def item_check(root,item):
    case=root/('row-'+str(item['row'])+'-'+item['mechanism'].replace('.','_'))
    sums=load(case/'SHA256.json')
    for name,digest in sums.items():
        path=(case/name).resolve()
        if not path.is_relative_to(case.resolve()) or sha(path)!=digest:raise ValueError('ITEM_SHA:'+name)
    run=load(case/'run.json')
    if run['status']!='COLLECTED_AWAIT_FINAL_CHAIN_REVIEW':raise ValueError('ITEM_NOT_COMPLETE')
    if run['mechanism']!=item['mechanism']:raise ValueError('ITEM_MECHANISM')
    audit(run['negative_audit']);audit(run['final_audit'])
    if sorted(r.get('rank',-1) for r in run['remove_permit'])!=[0,1] or any(r.get('leases')!=0 or r.get('owners')!=0 for r in run['remove_permit']):raise ValueError('PERMIT_CLEANUP_NOT_ZERO')
    return dict(mechanism=item['mechanism'],status='COLLECTED_SHA_AND_AUDIT_VERIFIED',run_sha256=sha(case/'run.json'),sums_sha256=sha(case/'SHA256.json'),qualification_granted=False)
def trial_check(root,item):
    case=root/('row-'+str(item['row'])+'-'+item['mechanism'].replace('.','_'))
    sums=load(case/'SHA256.json')
    required={'run.json','negative-audit.json','forced-audit.json','cycle0-audit.json','cycle1-audit.json','cycle2-audit.json','final-audit.json','direct-while-enabled.json'}
    if not required.issubset(sums):raise ValueError('TRIAL_REQUIRED_ORIGINALS')
    for name,digest in sums.items():
        p=(case/name).resolve()
        if not p.is_relative_to(case.resolve()) or sha(p)!=digest:raise ValueError('TRIAL_SHA:'+name)
    run=load(case/'run.json')
    if run['status']!='PASSED_AWAIT_REVIEW' or run['active_at_end'] or run['mechanism']!=item['mechanism']:raise ValueError('TRIAL_NOT_COMPLETE')
    if [x['requests'] for x in run['cycles']]!=[31,1,1]:raise ValueError('TRIAL_CYCLES')
    for name in required:
        if name.endswith('-audit.json'):audit(load(case/name))
    if run['commands'][0]['returncode']!=4 or any(c['returncode']!=0 for c in run['commands'][1:]):raise ValueError('TRIAL_COMMAND_EXIT')
    return dict(mechanism=item['mechanism'],status='COLLECTED_SHA_AND_AUDIT_VERIFIED',run_sha256=sha(case/'run.json'),sums_sha256=sha(case/'SHA256.json'),qualification_granted=False)

def check_item(root,item,job):
    if job.get('formal_admission') is True:return formal_check(root,item)
    return (trial_check if job.get('kind')=='b2row14' else item_check)(root,item)

def formal_check(root,item):
    """Check formal originals, never manufacture qualification from progress."""
    case=root/('row-'+str(item['row'])+'-'+item['mechanism'].replace('.','_'))
    sums=load(case/'SHA256.json')
    if not {'run.json','formal-audit.json','formal-audit.stdout','show.json'}<=set(sums):
        raise ValueError('FORMAL_REQUIRED_ORIGINALS')
    for name,digest in sums.items():
        p=(case/name).resolve()
        if not p.is_relative_to(case.resolve()) or sha(p)!=digest:raise ValueError('FORMAL_SHA:'+name)
    run=load(case/'run.json');formal=load(case/'formal-audit.json')
    if run['mechanism']!=item['mechanism']:raise ValueError('FORMAL_MECHANISM')
    if run['status'] not in ('PASSED_FORMAL_ENTRY_ONLY','PASSED_AWAIT_ORIGINAL_REVIEW'):
        raise ValueError('FORMAL_CASE_NOT_COMPLETE')
    if run.get('active_at_end') or run.get('permit_installed'):raise ValueError('FORMAL_ACTIVE_OR_PERMIT')
    audit(formal['ranks'])
    if sorted(r.get('rank',-1) for r in formal['formal'])!=[0,1] or any(r.get('permit_present') is not False for r in formal['formal']):
        raise ValueError('FORMAL_PERMIT_NOT_ABSENT')
    return dict(mechanism=item['mechanism'],status='COLLECTED_SHA_AND_AUDIT_VERIFIED',run_sha256=sha(case/'run.json'),sums_sha256=sha(case/'SHA256.json'),qualification_granted=False)

def controller_alive(root,pid):
    p=Path('/proc')/str(pid)/'cmdline'
    return p.exists() and str(root/'source/window.py').encode() in p.read_bytes().split(bytes([0]))

def archive_window(root):
    target=root/'originals.tar.gz';files={}
    if target.exists():
        record=load(root/'collection.json')
        if sha(target)!=record['archive_sha256']:raise ValueError('EXISTING_ARCHIVE_SHA')
        for name,item in record['files'].items():
            if sha(root/name)!=item['sha256']:raise ValueError('CLOSED_ORIGINAL_CHANGED:'+name)
        return record
    with tarfile.open(target,'w:gz') as tf:
        for p in sorted(root.rglob('*')):
            rel=p.relative_to(root)
            if rel.parts[0]=='venv' or rel.as_posix().startswith('source/wheels/') or p==target or not p.is_file():continue
            if p.is_symlink() or not p.resolve().is_relative_to(root):raise ValueError('ORIGINAL_PATH_ESCAPE')
            files[rel.as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p));tf.add(p,arcname=rel.as_posix())
    record=dict(root=str(root),status=load(root/'summary.json')['status'],archive_sha256=sha(target),files=files)
    save(root/'collection.json',record)
    # Independently read every archived byte before allowing the next window.
    with tarfile.open(target) as tf:
        members=tf.getmembers()
        if {m.name for m in members}!=set(files):raise ValueError('ARCHIVE_MEMBER_SET')
        for m in members:
            data=tf.extractfile(m).read()
            if len(data)!=files[m.name]['bytes'] or hashlib.sha256(data).hexdigest()!=files[m.name]['sha256']:raise ValueError('ARCHIVE_CONTENT_SHA')
    return record

def run(directory):
    import fcntl
    directory=Path(directory).resolve();base=Path('/home/dcat-q38-full-20261201')
    if not directory.is_relative_to(base) or directory==base:raise ValueError('OWNED_QUEUE_DIRECTORY_REQUIRED')
    signal.signal(signal.SIGHUP,signal.SIG_IGN)
    lock=(base/'cards2-5-queue.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=load(directory/'queue.json');digest=sha(directory/'queue.json')
    state_path=directory/'state.json'
    state=load(state_path) if state_path.exists() else dict(status='STARTING',items={},windows={},qualification_granted=False)
    if state.get('status') in ('FAILED','INTERRUPTED'):raise ValueError('EXPLICIT_REVIEWED_RESUME_PLAN_REQUIRED')
    if state.get('plan_sha256',digest)!=digest:raise ValueError('QUEUE_PLAN_CHANGED')
    state.update(plan_sha256=digest,pid=os.getpid(),executor_sha256=sha(__file__))
    def heartbeat(status=None):
        if status:state['status']=status
        state['updated_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime());save(state_path,state)
        save(directory/'heartbeat.json',dict(pid=os.getpid(),time=state['updated_utc'],status=state['status'],active_window=state.get('active_window'),completed_items=len(state['items'])))
    def check_pause():
        while (directory/'PAUSE').exists():heartbeat('PAUSED_AT_WINDOW_BOUNDARY');time.sleep(5)
    try:
        for spec in plan['windows']:
            key=spec['id'];old=state['windows'].get(key,{})
            if old.get('status')=='COLLECTED_SHA_AND_AUDIT_VERIFIED':continue
            check_pause()
            package=directory/spec['package']
            if sha(package)!=spec['archive_sha256']:raise ValueError('FIXED_TOOL_ARCHIVE_CHANGED')
            if shutil.disk_usage('/home').free<10*1024**3:raise ValueError('HOME_FREE_BELOW_10_GIB')
            if old.get('root'):
                root=Path(old['root']);process=None
                if not (root/'summary.json').exists() and not controller_alive(root,old['pid']):raise ValueError('CONTROLLER_GONE_REVIEW_REQUIRED')
            else:
                if Path('/run/dcatpfi/current/index.json').exists():raise ValueError('EXISTING_SERVICE_PRESERVED')
                root=base/('r4-registration-'+str(time.time_ns()));source=root/'source';source.mkdir(parents=True)
                with tarfile.open(package) as tf:
                    for m in tf.getmembers():
                        if not m.isfile() or not (source/m.name).resolve().is_relative_to(source):raise ValueError('INPUT_PATH_ESCAPE')
                    tf.extractall(source,filter='data')
                for name,item in load(source/'manifest.json').items():
                    if sha(source/name)!=item['sha256']:raise ValueError('FIXED_TOOL_FILE_SHA')
                job=load(source/'job.json')
                if job['mechanisms']!=spec['mechanisms'] or job['implementation_sha256']!=plan['implementation_sha256']:raise ValueError('APPROVED_SCOPE_OR_IDENTITY_CHANGED')
                process=subprocess.Popen([sys.executable,'-S',str(source/'window.py'),str(root)],stdin=subprocess.DEVNULL,stdout=(root/'controller.log').open('w'),stderr=subprocess.STDOUT,start_new_session=True)
                old=dict(status='RUNNING',root=str(root),pid=process.pid,tool_archive_sha256=spec['archive_sha256'])
                state['windows'][key]=old
            state['active_window']=key;heartbeat('RUNNING')
            job=load(root/'source/job.json');started=time.monotonic()
            while not (root/'summary.json').exists():
                if process is not None and process.poll() is not None:raise ValueError('CONTROLLER_EXIT_WITHOUT_SUMMARY')
                if time.monotonic()-started>10800:raise ValueError('WINDOW_MONITOR_EXCEEDED_THREE_HOURS')
                if (root/'state.json').exists():
                    try:progress=load(root/'state.json')
                    except json.JSONDecodeError:time.sleep(1);continue
                    state['active_phase']=progress.get('phase')
                    for done in progress.get('demos') or []:
                        if done['exit_code']!=0:continue
                        name=done['mechanism']
                        if name not in state['items']:
                            item=next(x for x in job['demos'] if x['mechanism']==name)
                            state['items'][name]=dict(check_item(root,item,job),window=key,tool_archive_sha256=spec['archive_sha256'])
                heartbeat();time.sleep(10)
            summary=load(root/'summary.json')
            if summary.get('isolation_removed') is not True:raise ValueError('ISOLATION_NOT_REMOVED')
            old['isolation_removed']=True;heartbeat('WINDOW_CLOSED_VERIFYING')
            collection=archive_window(root);old['archive_sha256']=collection['archive_sha256']
            if summary['status']!='PASSED_AWAIT_INDEPENDENT_REVIEW':raise ValueError('WINDOW_FAILED:'+key)
            for item in job['demos']:
                state['items'][item['mechanism']]=dict(check_item(root,item,job),window=key,tool_archive_sha256=spec['archive_sha256'])
            old['status']='COLLECTED_SHA_AND_AUDIT_VERIFIED';state['active_window']=None;heartbeat('BETWEEN_WINDOWS')
            if spec.get('pause_after'):
                (directory/'PAUSE').write_text('Independent review required after '+key+'\n');heartbeat('PAUSED_AWAIT_INDEPENDENT_REVIEW');return
        heartbeat('ALL_COLLECTED_INDEPENDENT_REVIEW_PENDING')
    except BaseException:
        if state.get('active_window') and 'root' in locals():
            (root/'stop-items').write_text('Executor verification failed; finish cleanup, do not start another item\n')
        state['error']=traceback.format_exc();heartbeat('FAILED');raise
    finally:fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':run(sys.argv[1])
