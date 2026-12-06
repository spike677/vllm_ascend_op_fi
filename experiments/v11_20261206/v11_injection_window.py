"""Reuse the bounded executor only after the matching readonly survey passes."""
import hashlib,json,pathlib
from v11_survey_window import SOURCE,IMAGE,MODELS

INITIAL={'b3.row18.norm_output','b3.row22.position_row_swap','b3.row39.accumulation_range'}
def need(ok,reason):
    if not ok:raise ValueError('V11_INJECTION_WINDOW_'+reason)
def load(p):return json.loads(pathlib.Path(p).read_bytes())
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def validate_root(root,config):
    need(root.parent.name=='v11-a2-20261206' and config['container'].startswith('dcat-v11-regression-'),'ROOT')
    need(config['profile'] in MODELS and config['source_manifest_sha256']==SOURCE,'SOURCE_OR_PROFILE')
    expected=('daily','rc1_daily_executor.py') if config['profile']=='qwen' else ('acceptance','v11_v2_executor.py')
    need((config['mode'],config['executor'])==expected and not config.get('negative_controls'),'FIXED_MODE_EXECUTOR')

def select(base,config):
    need(config.get('candidate_name')=='v11-a04' and config['source_manifest_sha256']==SOURCE,'CANDIDATE')
    return pathlib.Path(base)/'v11-candidates/a04'

def validate_candidate(candidate):
    manifest=load(candidate/'source-manifest.json');need(sha(candidate/'source-manifest.json')==SOURCE,'SOURCE_MANIFEST')
    cpu=load(candidate/'cpu.json');need(cpu['status']=='PASSED' and cpu['tests']==235 and not cpu['errors'] and not cpu['failures'],'CPU')
    need(cpu['files'] and all(manifest.get(n)==h for n,h in cpu['files'].items()),'CPU_BYTES')
    r=load(candidate/'no-device.json')
    need(r['status']=='PASSED' and r['tests']==235 and r['source_manifest_sha256']==SOURCE and r['no_devices'] is True and not r['source_imports'],'INSTALL')

def validate_launch(config,args,script):
    need(IMAGE in args and '--tensor-parallel-size 2' in script and '--enable-expert-parallel' not in script,'IMAGE_TP2_EP_OFF')
    need('python -m dcatpfi_tools.b3_serve' in script and 'b3_extension.B3Extension' in script,'PRODUCT_SERVER')
    mounts=[args[i+1] for i,v in enumerate(args[:-1]) if v in ('-v','--volume')]
    need([v for v in mounts if ':/model:' in v]==[MODELS[config['profile']]+':/model:ro'],'MODEL_READONLY')
    need(sum(v.endswith(':/candidate:ro') for v in mounts)==1,'CANDIDATE_READONLY')
    devices=[args[i+1].split(':')[0] for i,v in enumerate(args[:-1]) if v=='--device']
    cards=[v for v in devices if pathlib.Path(v).name.removeprefix('davinci').isdigit()]
    need(sorted(cards)==['/dev/davinci2','/dev/davinci5'],'CARDS')
    need('export LD_PRELOAD=/candidate/native/libb3_hccl_quant.so' in script,'ORIGINAL_HCCL_PRELOAD')
    return dict(status='PASSED',mode=config['mode'],profile=config['profile'],source_manifest_sha256=SOURCE)

def compare(boot,survey,names,profile):
    from survey_result_review import review
    expected=set(survey['ranks'][0]['recipes'])
    review(survey,expected_recipes=expected,require_c22_equivalent=profile=='qwen')
    need(boot.get('exit_code')==0 and boot.get('mode')==('daily' if profile=='qwen' else 'acceptance'),'BOOTSTRAP')
    rows=boot['ranks'];need(len(rows)==2 and {r['rank'] for r in rows}=={0,1} and all(r['ok'] for r in rows),'RANK_SET')
    need(names and set(names)<=expected,'PLAN_NAMES')
    if profile=='v2':need(set(names)<=INITIAL,'V2_SCOPE')
    proofs=[]
    for row in rows:
        previous=next(r for r in survey['ranks'] if r['rank']==row['rank'])['recipes'];actual=row['value']['recipes']
        need(set(actual)==expected,'CATALOGUE_SET')
        for name in names:
            a=actual[name];b=previous[name]['catalogue']
            need(a.get('supported') is True and b.get('supported') is True,'NOT_SUPPORTED:'+name)
            for field in ('recipe','recipe_sha256','targets'):
                need(a[field]==b[field],'SURVEY_BOOTSTRAP_'+field.upper()+':'+name)
        proofs.append(dict(rank=row['rank'],recipes=len(names),targets_and_recipes_equal=True))
    return dict(status='SURVEY_BOOTSTRAP_MATCHED',ranks=proofs,profile=profile,qualification_granted=False)

def validate_prerequisite(root,config):
    survey_root=root.parent/('s01' if config['profile']=='qwen' else 's02')
    state=load(survey_root/'window-state.json');need(state['phase']=='WINDOW_CLOSED' and not state.get('error') and state.get('readonly_proven') and state.get('isolation_removed'),'SURVEY_NOT_COMPLETE')
    need(state['source_manifest_sha256']==SOURCE,'SURVEY_SOURCE')
    manifest=load(survey_root/'SHA256SUMS.json')
    for n,h in manifest.items():need(sha(survey_root/n)==h,'SURVEY_ORIGINAL:'+n)
    return survey_root

def validate_bootstrap(root,config,boot):
    survey_root=validate_prerequisite(root,config)
    plan=load(root/'plan.json');names=[i['internal_name'] for i in plan['items']]
    result=compare(boot,load(survey_root/'survey.json'),names,config['profile'])
    result['survey_manifest_sha256']=sha(survey_root/'SHA256SUMS.json');return result


if __name__=='__main__':
    import sys,rc1_window
    rc1_window.run(sys.argv[1],policy=sys.modules[__name__])
