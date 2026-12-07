"""M candidate validation window; q04 must be sealed before taking devices."""
import hashlib,json,pathlib,sys
from v11_survey_window import IMAGE,MODELS

def load(path):return json.loads(pathlib.Path(path).read_bytes())
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def need(ok,reason):
    if not ok:raise ValueError('M_WINDOW_'+reason)

def validate_root(root,config):
    need(root.parent.name=='m-a2-20261207' and config['container'].startswith('dcat-v11-m-'),'ROOT')
    need(config['mode']=='daily' and config['executor']=='m_executor.py' and not config.get('negative_controls'),'MODE')
    need(config['card_policy']=='NEVER_STOP_OTHERS','CARD_POLICY')

def select(base,config):
    need(config['candidate_name']=='m03','CANDIDATE')
    return pathlib.Path(base)/'v11-candidates/m03'

def validate_candidate(candidate):
    expected=sha(candidate/'source-manifest.json')
    need(candidate.name=='m03','SOURCE_CANDIDATE')
    cpu=load(candidate/'cpu.json');installed=load(candidate/'no-device.json')
    need(cpu['status']=='PASSED' and cpu['tests']==298 and cpu['skipped']==1,'CPU')
    need(installed['status']=='PASSED' and installed['tests']==298 and installed['skipped']==0
         and installed['no_devices'] and not installed['source_imports']
         and installed['source_manifest_sha256']==expected,'INSTALLED')

def validate_prerequisite(root,config):
    q04=root.parent.parent/'v11-a2-20261206/q04'
    state=load(q04/'window-state.json')
    need(state['phase']=='WINDOW_CLOSED' and state.get('final_cleanup_proven')
         and state.get('isolation_removed') and not state.get('error'),'Q04_CLOSED')
    sealed=load(root/'q04-seal.json')
    need(sealed['status']=='SEALED' and sealed['review_status']=='PASSED'
         and sealed['original_manifest_sha256']==sha(q04/'SHA256SUMS.json'),'Q04_SEALED')

def validate_launch(config,args,script):
    need(IMAGE in args and '--tensor-parallel-size 2' in script and '--enable-expert-parallel' not in script,'IMAGE_GROUP')
    need('python -m dcatpfi_tools.b3_serve' in script and 'b3_extension.B3Extension' in script,'SERVER')
    mounts=[args[i+1] for i,v in enumerate(args[:-1]) if v in ('-v','--volume')]
    need([v for v in mounts if ':/model:' in v]==[MODELS['qwen']+':/model:ro'],'MODEL_READONLY')
    need(sum(v.endswith(':/candidate:ro') for v in mounts)==1,'CANDIDATE_READONLY')
    devices=[args[i+1].split(':')[0] for i,v in enumerate(args[:-1]) if v=='--device']
    cards=[v for v in devices if pathlib.Path(v).name.removeprefix('davinci').isdigit()]
    need(sorted(cards)==['/dev/davinci2','/dev/davinci5'],'CARDS')
    need('DCAT_B3_VALIDATION_CONFIG=/evidence/validation.json' in script
         and 'DCAT_B3_VALIDATION_SHA256='+config['input_manifest']['validation.json'] in script,'VALIDATION_MANIFEST')
    need('DCAT_ENVIRONMENT_IDENTITY=/evidence/installed-identity.json' in script
         and 'DCAT_ENVIRONMENT_IDENTITY_SHA256=' in script and 'DCAT_IMAGE_DIGEST='+IMAGE in script,'STARTUP_IDENTITY')
    need('export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so' in script,'NATIVE_UNCHANGED')
    return dict(status='PASSED',qualification_granted=False)

def validate_bootstrap(root,config,boot):
    need(boot['exit_code']==0 and boot['mode']=='daily','BOOTSTRAP')
    rows=boot['ranks'];need(len(rows)==2 and {r['rank'] for r in rows}=={0,1} and all(r['ok'] for r in rows),'RANKS')
    names=[i['internal_name'] for i in load(root/'plan.json')['items']]
    reports=[]
    for r in rows:
        values=r['value'];need(values['model_step_observer'],'OBSERVER')
        for name in names:
            item=values['recipes'][name];environment=item['environment']
            need(item['supported'] and environment['state'] in ('available_unvalidated','validated'),
                 'CAPABILITY:'+name+':'+str(environment.get('reason')))
            reports.append(dict(rank=r['rank'],name=name,state=environment['state'],
                                environment_sha256=environment['environment_sha256'],targets=len(item['targets'])))
    return dict(status='PROBED_NOT_QUALIFIED',capabilities=reports,qualification_granted=False)

if __name__=='__main__':
    import rc1_window
    rc1_window.run(sys.argv[1],policy=sys.modules[__name__])
