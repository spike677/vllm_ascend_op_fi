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
    check(all(k in report['examples'] for k in ('1-multi','2-multi','8-multi')),'EXAMPLES')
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


def check_progress(mode,case,past,rows):
    check(len(rows)==2 and [x['rank'] for x in rows]==[0,1],'ORDER')
    check(rows[0]['membership_sha256']==rows[1]['membership_sha256'] and
          rows[0]['batches']==rows[1]['batches'],'MEMBERS')
    batch={'one':1,'two':2,'eight':8,'mix':2}[case]
    for i,r in enumerate(rows):
        cnt=r['attempts']
        prev=past[i] if past else None
        def delta(key):return cnt[key]-(prev['attempts'][key] if prev else 0)
        check(not r['idle'] and r['pins']==4 and not r['first_failure'] and
              not r['missing'] and not r['rejected'] and not cnt['failed'] and
              r['mode']==mode and r['steps']==cnt['attempts']==cnt['consumed'],'ACTIVE')
        check((not prev or r['gain']==prev['gain']) and
              delta('consumed')==delta('hits')+delta('skips')>0,'CUMULATIVE')
        earlier=prev['batches'] if prev else {}
        changes={k:r['batches'].get(k,0)-earlier.get(k,0) for k in r['batches'].keys() | earlier.keys()}
        check(changes.get(str(batch)+'-multi',0)>0 and min(changes.values())>=0 and
              sum(changes.values())==delta('consumed'),'ACTUAL_BATCH')
        if mode=='control':
            check(not cnt['hits'] and r['skipped']=={'CONTROL':cnt['consumed']},'CONTROL')
        elif mode.startswith('shared_') and batch==1:
            check(not delta('hits') and r['skipped'].get('NOT_CO_SCHEDULED')==delta('skips'),'SINGLE')
        else:
            check(delta('hits')>0,'SUBSEQUENT_USE')


def audit_sequence(folder,get,rec,partial):
    followup=rec['state'].get('followup',False)
    expected=(['control','requant_scale','requant_scale','transfer_only'] if followup else
              ['control','requant_scale','outlier','shared_int8','shared_7','transfer_only','requant_scale'])
    if partial:
        check(rec['state']['phase']=='FAILED' and not (folder/'completed.json').exists(),'PARTIAL')
        check('ValueError: D032_OFF_TOKEN_DRIFT' in (folder/'trial.log').read_text(errors='replace'),'FIRST_FAILURE')
        cycles=[read(p) for p in sorted(folder.glob('*-summary.json'))]
        check(0<len(cycles)<=len(expected) and not all(cycles[-1]['restored'].values()),'STOP')
        rec['first_failure']='D032_OFF_TOKEN_DRIFT'
        rec['not_executed']=expected[len(cycles):]
    else:
        check(rec['state']['phase']=='FINISHED' and get('completed')['status']=='DONE','FINAL')
        cycles=get('completed')['cycles']
        check(len(cycles)==len(expected),'CYCLES')
    for n,c in enumerate(cycles):
        mode=expected[n]
        check(c['name']==str(n)+'-'+mode and c['mode']==mode and
              c['gain']==(64 if mode in ('requant_scale','outlier','transfer_only') else 1),'SCHEDULE')
    return cycles


def check_repeats(get,label,n):
    base=get('baseline-eight')
    check(len(base)==8,'B8')
    diff=[]
    for index in range(n):
        rows=get(label+'-'+str(index))
        check(len(rows)==8 and [x['prompt_tokens'] for x in rows]==[x['prompt_tokens'] for x in base] and
              all(x['finish']=='length' and len(x['tokens'])==4 for x in rows),'B8_REPEAT')
        diff.append([k for k,(a,b) in enumerate(zip(rows,base)) if a['tokens']!=b['tokens']])
    saved=get(label+'-diff')
    check(saved==dict(different_indices=diff,total=n,reference='baseline-eight'),'B8_DIFF')
    return saved


def verify_followup(get,cycles,first):
    original=get('target-initial')
    check(get('target-warmed')==original and [i['rank'] for i in original]==[0,1],'START')
    for row in original:
        check(row['idle'] and row['weight']['shape']==[2048,4608] and row['scale']['shape']==[4608] and
              row['weight']['nbytes']==2048*4608 and row['scale']['nbytes']==4608*2,'TARGET_SHAPE')
        for tensor in ('weight','scale'):
            h=row[tensor]['sha256']
            check(len(h)==64 and len(bytes.fromhex(h))==32,'HASH')
    result=dict(logical_bytes=original,untouched=check_repeats(get,'untouched',10),after={})
    for cycle in cycles:
        name=cycle['name']
        check(get(name+'-target')==get(name+'-final')==original and get(name+'-audit')==first,'FINAL_BYTE_OR_RANK_DRIFT')
        if cycle['mode']=='transfer_only' or not all(cycle['restored'].values()):
            result['after'][name]=check_repeats(get,name+'-repeat',5)
    return result


def audit(folder,rec,*,partial=False):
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
    cycles=audit_sequence(folder,get,rec,partial)
    if rec['state'].get('followup'):
        rec['followup_evidence']=verify_followup(get,cycles,first)
    for cycle in cycles:
        name=cycle['name']
        check(cycle==get(name+'-summary') and get(name+'-before')==get(name+'-after')==first,'IDENTITY')
        opened=get(name+'-open')
        check([x['rank'] for x in opened]==[0,1] and all(x['pins']==4 and not x['idle']
              and (x['mode'],x['gain'])==(cycle['mode'],cycle['gain']) for x in opened),'ARM')
        end=get(name+'-close')
        last=0
        timeline=[]
        past=None
        for case in cases:
            data=get(name+'-read-'+case)
            check_progress(cycle['mode'],case,past,data)
            past=data
            step=data[0]['attempts']['consumed']
            check(step>last and step==data[1]['attempts']['consumed'],'CONSUMER')
            last=step
            before,fault,after=[get(t+case) for t in ('baseline-',name+'-fault-',name+'-off-')]
            check(compare(before,fault)==cycle['changed'][case],'DELTA')
            check(len(before)=={'one':1,'two':2,'eight':8,'mix':2}[case],'SIZE')
            restored=(compare(before,after)==0)
            check(cycle['restored'][case] is restored,'RESTORE_RECORD')
            check(restored or (partial and cycle==cycles[-1]),'RESTORE')
            mismatch=[dict(index=i,baseline=a['tokens'],during=b['tokens'],after=c['tokens'])
                      for i,(a,b,c) in enumerate(zip(before,fault,after)) if a['tokens']!=c['tokens']]
            timeline.append(dict(batch=case,off_mismatches=mismatch,cumulative_steps=last,cumulative_hits=[x['attempts']['hits'] for x in data],
                                 answers_changed=sum(a['text']!=b['text'] for a,b in zip(before,fault))))
        for rank in range(2):
            item=end[rank]
            check(item['membership_sha256']==data[rank]['membership_sha256'] and item['rank']==rank,'DRIFT')
            check(item==dict(data[rank],idle=True,pins=0),'CLOSE_DRIFT')
            verify(item)
        observations=[{k:check_example(x,k) for k in x['examples'] if k in ('1-multi','2-multi','8-multi')} for x in end]
        rec['results'].append(dict(summary=cycle,timeline=timeline,observations=observations,
           first_valid_examples=[x['examples'] for x in end],membership_sha256=end[0]['membership_sha256']))
    rec['review_scope']='failed_window_partial' if partial else 'complete_window'


def routes(folder,rec):
    log=folder/'trial.log'
    if not log.is_file():
        return
    needles=('QSA indexer is using','QSA is using','QSA hotpath','GBSA is using','QSA attention is using',
             'GBSA backend','Using Qwen4 cache grouping','Enabled custom fusions:')
    records=[]
    seen=set()
    for number,line in enumerate(log.read_text(errors='replace').splitlines(),start=1):
        if any(k in line for k in needles):
            # Strip process identity and timestamps. This is a log observation,
            # not a per-rank kernel proof.
            text=line.split('] ',1)[-1][:240]
            if text not in seen and len(records)<24:
                seen.add(text)
                records.append(dict(line=number,detail=text))
    rec['startup_observations']=dict(log_sha256=digest(log),records=records,
        scope='engine_log_only',all_rank_execution_proven=False)


def review(rev,stage):
    folder,rec=collect(rev,'device' if stage=='partial' else stage)
    if stage=='partial':
        routes(folder,rec)
        audit(folder,rec,partial=True)
    state=rec['state']
    if stage=='device':routes(folder,rec)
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
