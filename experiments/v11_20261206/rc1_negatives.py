"""Pre-request negative controls on an idle dedicated frozen-c22 instance."""
import copy,hashlib,json,subprocess,time,urllib.request,uuid
from pathlib import Path
from rc1_acceptance_review import audit_zero


def payloads(boot,members):
    rows=boot['ranks'];name='b3.row18.norm_output'
    digest=rows[0]['value']['recipes'][name]['recipe_sha256']
    base=dict(name=name,owner='negative-'+uuid.uuid4().hex,generation=1,
              contract=dict(call_id=uuid.uuid4().hex,mode='acceptance',recipe_sha256=digest,
                            members=list(members),boot_ids={str(r['rank']):r['value']['boot_id'] for r in rows}))
    cases=[]
    for label in ('missing_rank','duplicate_rank','wrong_boot','wrong_mode','extra_recipe_parameter'):
        value=copy.deepcopy(base)
        if label=='missing_rank':value['contract']['members']=list(members[:-1])
        if label=='duplicate_rank':value['contract']['members']=[members[0]]*len(members)
        if label=='wrong_boot':value['contract']['boot_ids']={str(r):'invalid-boot' for r in members}
        if label=='wrong_mode':value['contract']['mode']='daily'
        if label=='extra_recipe_parameter':value['strength']=2
        cases.append((label,value))
    return cases


def run(root):
    root=Path(root);state=json.loads((root/'window-state.json').read_bytes());container=state['container']
    folder=root/'negative-controls';folder.mkdir(exist_ok=False);url='http://127.0.0.1:'+str(state['port'])
    def post(label,path,payload):
        request=urllib.request.Request(url+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(request,timeout=60) as response:raw=response.read()
        (folder/(label+'.json')).write_bytes(raw);return json.loads(raw)
    group=post('actual-group','/collective_rpc',dict(method='demoncat_b3',args=['group',{}],timeout=30))['results']
    members=group[0]['value']['members']
    if sorted(r['rank'] for r in group)!=sorted(members) or not all(r['ok'] and r['value']['members']==members for r in group):
        raise ValueError('NEGATIVE_ACTUAL_GROUP_INVALID')
    def audit(label):
        value=post(label,'/b3/control',dict(action='audit'))
        if not audit_zero(value,members):raise ValueError('NEGATIVE_REQUIRES_IDLE_CLEAN_INSTANCE')
        return value
    before=audit('before');boot=post('bootstrap','/b3/control',dict(action='bootstrap'));results=[]
    if boot.get('mode')!='acceptance':raise ValueError('NEGATIVE_ACCEPTANCE_REQUIRED')
    for label,payload in payloads(boot,members):
        value=post(label,'/collective_rpc',dict(method='demoncat_b3',args=['enable',payload],timeout=30))
        rows=value.get('results',[])
        if sorted(r['rank'] for r in rows)!=sorted(members) or any(r.get('ok') is not False for r in rows):
            raise ValueError('NEGATIVE_WORKER_DID_NOT_REFUSE:'+label)
        after=audit(label+'-after')
        if before['ranks']!=after['ranks']:raise ValueError('NEGATIVE_CHANGED_STATE:'+label)
        results.append(dict(name=label,status='PASSED',codes={str(r['rank']):r['code'] for r in rows}))
    commands=[('unknown_name',['dcatpfi-b3-registry','enable','not.a.b3.recipe'],4),
              ('old_name',['dcatpfi-b3-registry','enable','18.api_half'],4),
              ('extra_cli_parameter',['dcatpfi-b3-registry','enable','norm.output_gain','--strength','2'],2)]
    for label,command,expected in commands:
        value=subprocess.run(['docker','exec',container,*command],capture_output=True,text=True,timeout=60)
        (folder/(label+'.stdout')).write_text(value.stdout);(folder/(label+'.stderr')).write_text(value.stderr)
        if value.returncode!=expected:raise ValueError('NEGATIVE_CLI_EXIT:'+label)
        if audit(label+'-after')['ranks']!=before['ranks']:raise ValueError('NEGATIVE_CHANGED_STATE:'+label)
        results.append(dict(name=label,status='PASSED',returncode=value.returncode))
    code="from fault_injection.b3.native import configuration\nimport sys\ntry: configuration()\nexcept ValueError as e: print(str(e));sys.exit(4)\nraise RuntimeError('unexpected acceptance')"
    for label,env,reason in [('native_wrong_path','DCAT_B3_NATIVE_LIBRARY=/not-present/native.so','B3_NATIVE_TRUSTED_LIBRARY_REQUIRED'),
                             ('native_wrong_sha','DCAT_B3_NATIVE_SHA256='+'0'*64,'B3_NATIVE_LIBRARY_SHA_MISMATCH')]:
        # Docker exec has its own environment, so provide the actual trusted path
        # and SHA explicitly before applying the single negative override.
        settings={'DCAT_B3_NATIVE_LIBRARY':'/baseline/native/libdcat_postwrite.so',
                  'DCAT_B3_NATIVE_SHA256':'d9aa0d9488c5c1e8f7fca10c297e4968687ceb6a24866d8346bd33a58afce274'}
        key,val=env.split('=',1);settings[key]=val;command=['docker','exec']
        for key,val in settings.items():command+=['-e',key+'='+val]
        value=subprocess.run(command+[container,'python','-c',code],capture_output=True,text=True,timeout=60)
        (folder/(label+'.stdout')).write_text(value.stdout);(folder/(label+'.stderr')).write_text(value.stderr)
        if value.returncode!=4 or reason not in value.stdout:raise ValueError('NEGATIVE_NATIVE_REFUSAL:'+label)
        if audit(label+'-after')['ranks']!=before['ranks']:raise ValueError('NEGATIVE_CHANGED_STATE:'+label)
        results.append(dict(name=label,status='PASSED',returncode=4,code=reason,library_not_loaded=True))
    document=dict(status='PASSED',source_manifest_sha256=state['source_manifest_sha256'],members=members,
                  checks=results,qualification_granted=False,
                  remaining=['duplicate inject and liveness in each cycle','frozen CPU single-rank refusal and trace tampering review'])
    document['originals']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir() if p.is_file()}
    (root/'negative-controls.json').write_text(json.dumps(document,indent=2)+'\n');return document
