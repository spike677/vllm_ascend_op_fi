"""Launch the reviewed formal queue once, after all 49 fresh chains and L3."""
import argparse,hashlib,json,subprocess
from pathlib import Path

REMOTE='/home/dcat-q38-full-20261201/b2-formal-queue-20261205'
PRIOR='/home/dcat-q38-full-20261201/b2-server-queue-20261205'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
load=lambda p:json.loads(Path(p).read_bytes())

def remote(code):
    compile(code,'formal-queue-control','exec')
    p=subprocess.run(['ssh','npu-dual','/root/miniconda3/bin/python','-S','-'],input=code.encode(),capture_output=True)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace'))
    return json.loads(p.stdout)

def launch(queue,authority,preflight,output,remote_root=None,reviewed_transition=None):
    output=Path(output)
    if output.exists():raise ValueError('NEW_QUEUE_LAUNCH_RECORD_REQUIRED')
    q,pre=load(queue),load(preflight)
    target_root=remote_root or REMOTE
    if not target_root.startswith('/home/dcat-q38-full-20261201/b2-') or '/' in target_root.removeprefix('/home/dcat-q38-full-20261201/') or '..' in target_root:
        raise ValueError('OWNED_NEW_QUEUE_ROOT_REQUIRED')
    compiled_path=Path(authority)/'compile-review.json' if not reviewed_transition else Path('.codex-tmp/b2/worker-single-authority/compile-review.json')
    compiled=load(compiled_path)
    registry=Path(authority)/'formal-registry.json'
    if q['status']!='ALL_FINAL_CHAINS_VERIFIED_L3_PENDING' or any(g['status']!='FINAL_CHAINS_VERIFIED' for g in q['groups']):raise ValueError('ALL_49_CHAINS_REQUIRED')
    if sum(len(g['mechanisms']) for g in q['groups'])!=49 or compiled['registered']!=49:raise ValueError('FRESH_49_L3_REQUIRED')
    text_only=pre.get('scope')=='TEXT_ONLY_HOST_MIGRATION'
    if pre['status']!='PASSED' or len(pre['items'])!=(1 if text_only else 5) or pre['registry_sha256']!=sha(registry):raise ValueError('FORMAL_PREFLIGHT_REQUIRED')
    plan=dict(schema=1,purpose='TEXT_ONLY_HOST_MIGRATION' if text_only else 'FORMAL_NO_PERMIT_FIVE_PROFILES_AND_LARGE_CONFIG',implementation_sha256=q['implementation_sha256'],source_commit=q['source_commit'],windows=[],reviews=dict(chains=sha(queue),compiled=sha(compiled_path),preflight=sha(preflight),registry=sha(registry)))
    if reviewed_transition:
        migration,reg=load(reviewed_transition),load(registry)
        if (migration['status']!='REVIEWED_AUTHORIZATION_AND_POLICY_ONLY'
            or migration['changed_files'] not in (['dcatpfi_tools/serving_start.py'],['dcatpfi_tools/capability_cache.py','dcatpfi_tools/display_renderer.py','dcatpfi_tools/reference_host/session.py','dcatpfi_tools/scheduler_control.py','dcatpfi_tools/serving.py','dcatpfi_tools/serving_start.py'])
            or migration['before_implementation_sha256']!=q['implementation_sha256']
            or migration['after_implementation_sha256']!=reg['implementation_sha256']
            or reg['transition']['review_sha256']!=sha(reviewed_transition)):
            raise ValueError('EXACT_REVIEWED_DEADLINE_TRANSITION_REQUIRED')
        source_registry=load('.codex-tmp/b2/worker-single-authority/formal-registry.json')
        if reg['records']!=source_registry['records']:raise ValueError('SOURCE_49_L3_CHANGED')
        plan.update(implementation_sha256=reg['implementation_sha256'],source_commit=load(Path(pre['items'][0]['package'])/'prepare.json')['source_commit'])
        plan['reviews']['migration']=sha(reviewed_transition)
    uploads=[];names=[]
    for i,item in enumerate(pre['items']):
        package=Path(item['package'])/'input.tar.gz'
        if sha(package)!=item['archive_sha256']:raise ValueError('FORMAL_PREFLIGHT_PACKAGE_CHANGED')
        target='profile-'+str(i)+'.tar.gz';names+=item['mechanisms'];uploads.append((package,target))
        plan['windows'].append(dict(id='formal-profile-'+str(i),package=target,archive_sha256=item['archive_sha256'],mechanisms=item['mechanisms']))
    expected={n for g in q['groups'] for n in g['mechanisms']}
    if text_only:
        if not reviewed_transition or len(names)!=36 or any(x['profile']!='text_1024_tokens4' for x in pre['items']):raise ValueError('EXPLICIT_TEXT_MIGRATION_REQUIRED')
        expected={r['l3']['mechanism'] for r in load(registry)['records'] if r['l3']['mechanism'] in names}
    if len(names)!=len(set(names)) or set(names)!=expected:raise ValueError('EXACT_FORMAL_MECHANISMS')
    executor=Path(__file__).with_name('server_queue.py');executor_sha=sha(executor)
    # No existing controller, queue or original is overwritten. The server
    # executor also takes the same card2/5 lock before starting any window.
    code="""import pathlib,json
p=pathlib.Path(@PRIOR@);s=json.loads((p/'state.json').read_bytes())
assert s['status']=='ALL_COLLECTED_INDEPENDENT_REVIEW_PENDING' and len(s['items'])==49
assert not s.get('active_window') and not (p/'PAUSE').exists()
cmd=pathlib.Path('/proc')/str(s['pid'])/'cmdline'
assert not cmd.exists() or str(p/'server_queue.py').encode() not in cmd.read_bytes().split(bytes([0])), 'PRIOR_EXECUTOR_STILL_RUNNING'
assert not pathlib.Path('/run/dcatpfi/current/index.json').exists(), 'EXISTING_SERVICE_PRESERVED'
root=pathlib.Path(@REMOTE@);root.mkdir(exist_ok=False)
(root/'PAUSE').write_text('Formal inputs uploading; not released')
print(json.dumps(dict(status='NEW_FORMAL_QUEUE_RESERVED',root=str(root))))
""".replace('@PRIOR@',repr(PRIOR)).replace('@REMOTE@',repr(target_root))
    reserved=remote(code);output.mkdir(parents=True,exist_ok=False)
    (output/'reserved.json').write_text(json.dumps(reserved,indent=2)+'\n')
    path=output/'queue.json';path.write_text(json.dumps(plan,indent=2)+'\n')
    uploads.extend(((path,'queue.json'),(executor,'server_queue.py')))
    for path,target in uploads:
        p=subprocess.run(['scp',str(path),'npu-dual:'+target_root+'/'+target],capture_output=True)
        if p.returncode:raise RuntimeError('UPLOAD_STOPPED_WITH_PAUSE:'+p.stderr.decode(errors='replace'))
    code="""import pathlib,json,hashlib,subprocess,time
root=pathlib.Path(REMOTE)
assert hashlib.sha256((root/'queue.json').read_bytes()).hexdigest()==PLAN_SHA
assert hashlib.sha256((root/'server_queue.py').read_bytes()).hexdigest()==EXECUTOR_SHA
plan=json.loads((root/'queue.json').read_bytes())
for w in plan['windows']:
 assert hashlib.sha256((root/w['package']).read_bytes()).hexdigest()==w['archive_sha256']
assert (root/'PAUSE').exists() and not (root/'state.json').exists()
p=subprocess.Popen(['/root/miniconda3/bin/python','-S','-u',str(root/'server_queue.py'),str(root)],stdin=subprocess.DEVNULL,stdout=(root/'executor.log').open('xb'),stderr=subprocess.STDOUT,start_new_session=True)
for _ in range(20):
 time.sleep(.5)
 assert p.poll() is None,'FORMAL_EXECUTOR_EXITED'
 if (root/'heartbeat.json').exists():break
s=json.loads((root/'heartbeat.json').read_bytes());assert s['status']=='PAUSED_AT_WINDOW_BOUNDARY'
(root/'PAUSE').rename(root/'formal-release-authorized.txt')
print(json.dumps(dict(status='FORMAL_SERVER_QUEUE_RUNNING',pid=p.pid,root=str(root),plan_sha256=PLAN_SHA,executor_sha256=EXECUTOR_SHA)))
""".replace('REMOTE',repr(target_root)).replace('PLAN_SHA',repr(sha(output/'queue.json'))).replace('EXECUTOR_SHA',repr(executor_sha))
    result=remote(code);(output/'launch.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('queue','authority','preflight','output'):p.add_argument('--'+n,required=True)
    p.add_argument('--remote-root');p.add_argument('--reviewed-transition')
    print(json.dumps(launch(**vars(p.parse_args()))))
