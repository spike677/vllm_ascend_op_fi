import subprocess as sp
import hashlib,json
from pathlib import Path
from q4_compare19 import sha,pack,check,read,digest,R,O
from build_d032_19 import WHEEL,ROOT

DIR=O/'upgrade19'


def collect(rev,kind):
    check(kind in ('device','check') and rev.startswith('r') and rev[1:].isdigit(),'NAME')
    name='dcat-blue-1215-d032-'+rev
    base=ROOT/'.codex-tmp'/name
    folder=base/kind
    remote='/home/dcat-q38-full-20261201/'+name+'/'+kind
    if not folder.exists():
        sp.run(['scp','-o','BatchMode=yes','-q','-r','npu-dual:'+remote,str(base)],timeout=180,check=True)
    proof=read(folder/'files.json')
    check({p.name:digest(p) for p in folder.iterdir() if p.name!='files.json'}==proof,'PC_FILES')
    state=read(folder/'state.json')
    inputs=read(base/'in/inputs.json')
    check(all(digest(base/'in'/k)==v for k,v in inputs.items()),'ARTIFACT')
    check(digest(base/'in/inputs.json')==state['inputs'] and state['image']==read(R/'a2-check.json')['identity']['config_id'],'INPUT')
    return folder,dict(revision=rev,kind=kind,archive_sha256=digest(folder/'files.json'),
        count=len(proof),wheel=inputs[WHEEL],module_manifest=inputs['modules.json'],
        state=state,qualification_granted=False)


def verify(report):
    counts=report['attempts']
    check(report['idle'] and report['pins']==0,'PINS')
    check(not report['first_failure'] and not report['missing'] and not report['rejected'],'ERROR')
    check(counts['consumed']==counts['attempts']==report['steps']==sum(report['batches'].values()) and
          counts['hits']+counts['skips']==counts['consumed'] and not counts['failed'],'COUNTS')
    check(all(report['batches'].get(str(n)+'-multi',0)>0 for n in (1,2,8)),'DEMOGRAPHICS')
    return counts


def check_example(report,label):
    x=report['examples'][label]
    detail=x['detail']
    count=int(label.split('-')[0])
    sample=detail['metrics']
    mode=report['mode']
    require_change=mode!='control' and not (mode.startswith('shared_') and count==1)
    expected='CHANGED' if require_change else ('CONTROL' if mode=='control' else 'NOT_CO_SCHEDULED')
    check(sample['mode']==mode and sample['gain']==report['gain'] and detail['code']==expected,'MODE')
    check(len(x['per_request_output'])==len(sample['per_request'])==detail['requests']==count,'GROUPED')
    check(sample['n_tokens']==detail['tokens'] and not sample['qualification_granted'],'SAMPLE_SCOPE')
    codes=scales=zeros=merged=normal=changed=prev=0
    scale=set()
    for i,row in enumerate(sample['per_request']):
        check(row['ordinal']==i and row['start']==prev and row['stop']-prev==row['tokens']>0,'RANGE')
        prev=row['stop']
        check((row['q_before']!=row['q_used'])==(row['code_changes']>0),'INTEGER')
        check((row['scale_before']['digest']!=row['scale_used']['digest'])==(row['scale_changes']>0),'SCALE')
        if mode.startswith('shared_') and count>1:
            check(row['scale_used']['codes']==1 and row['scale_used']['min']==row['scale_used']['max'],'SHARED')
            scale.add(row['scale_used']['min'])
        check(row['normal_elements']==row['tokens']*(row['columns']-int(mode=='outlier')),'NORMAL')
        changed+=int(row['code_changes']+row['scale_changes']>0)
        codes+=row['code_changes']
        scales+=row['scale_changes']
        normal+=row['normal_elements']
        zeros+=row['zeros_used']-row['zeros_before']
        merged+=row['merged_normal_pairs']
    check(prev==detail['tokens'] and changed==detail['changed_requests'],'CHANGES')
    if not require_change:
        check(codes==scales==zeros==merged==0,'UNEXPECTED_WRITE')
    elif mode=='transfer_only':
        check(codes==zeros==merged==0 and scales==prev,'TRANSFER_ISOLATION')
    else:
        check(codes>0 and scales>0 and len(scale)<=1,'NO_EFFECT')
    return dict(changed_requests=changed,changed_codes=codes,changed_scales=scales,normal_elements=normal,
                additional_zeros=zeros,new_collisions=merged,scale=next(iter(scale)) if scale else None)


def audit(folder,rec):
    get=lambda n:read(folder/(n+'.json'))
    first=get('initial')
    setup=get('setup')
    check(len(first)==2 and [x['rank'] for x in first]==[0,1] and all(x['idle'] for x in first),'RANKS')
    check(all(x['identity']['software']==setup['imports'] and x['identity']['tp']==[0,1] and
              x['identity']['eager'] and x['identity']['capacity']==8 for x in first),'INSTANCE')
    check(setup['imports']['manifest']==rec['module_manifest'],'INSTALL')
    rec['worker']=[{k:v for k,v in x['identity'].items() if k not in ('pid','boot','software')} for x in first]
    rec['installed']=setup['imports']
    rec['results']=[]
    cases=('one','two','eight','mix')
    def tokens(data):return [a['tokens'] for a in data]
    def compare(x,y):
        check([r['prompt_tokens'] for r in x]==[r['prompt_tokens'] for r in y] and all(len(r['tokens'])==4 for r in x+y),'SAMPLE')
        return sum(a!=b for a,b in zip(tokens(x),tokens(y)))
    for cycle in get('completed')['cycles']:
        name=cycle['name']
        check(cycle==get(name+'-summary') and get(name+'-before')==get(name+'-after')==first,'IDENTITY')
        check(all(x['pins']==4 and not x['idle'] for x in get(name+'-open')),'ARM')
        end=get(name+'-close')
        last=0
        timeline=[]
        for case in cases:
            data=get(name+'-read-'+case)
            check(data[0]['membership_sha256']==data[1]['membership_sha256'],'MEMBERS')
            step=data[0]['attempts']['consumed']
            check(step>last and step==data[1]['attempts']['consumed'],'CONSUMER')
            last=step
            before,fault,after=[get(t+case) for t in ('baseline-',name+'-fault-',name+'-off-')]
            check(compare(before,fault)==cycle['changed'][case],'DELTA')
            check(compare(before,after)==0 and cycle['restored'][case],'RESTORE')
            timeline.append(dict(batch=case,cumulative_steps=last,cumulative_hits=[x['attempts']['hits'] for x in data],
                                 answers_changed=sum(a['text']!=b['text'] for a,b in zip(before,fault))))
        for rank in range(2):
            item=end[rank]
            check(item['membership_sha256']==data[rank]['membership_sha256'] and item['rank']==rank,'DRIFT')
            verify(item)
        observations=[{k:check_example(x,k) for k in x['examples'] if k in ('1-multi','2-multi','8-multi')} for x in end]
        rec['results'].append(dict(summary=cycle,timeline=timeline,observations=observations,
           first_valid_examples=[x['examples'] for x in end],membership_sha256=end[0]['membership_sha256']))
    check(len(rec['results'])==7 and [v['summary']['mode'] for v in rec['results']]==
          ['control','requant_scale','outlier','shared_int8','shared_7','transfer_only','requant_scale'],'CYCLES')


def review(rev,stage):
    folder,rec=collect(rev,stage)
    state=rec['state']
    if state['phase']=='FINISHED':
        if stage=='check':
            gate=read(folder/'precheck.json')
            check(not gate['devices_used'] and not gate['model_loaded'] and gate['software']['manifest']==rec['module_manifest'],'PREFLIGHT')
            rec['gate']=gate
        else:
            audit(folder,rec)
    target=DIR/('row10-q4-'+rev+'-'+stage+'.json')
    check(not target.exists() or target.read_bytes()==pack(rec),'OUTPUT_DRIFT')
    target.write_bytes(pack(rec))
    print(target.name,state['phase'],rec['count'],rec['archive_sha256'])


if __name__=='__main__':
    import sys
    review(*sys.argv[1:])
