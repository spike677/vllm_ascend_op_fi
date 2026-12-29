"""Match score controls and measured hidden-row traces."""
from pathlib import Path
import json
import re
import tarfile
import numpy as np
from .receipts import OUTPUT, check, read, read_archive, sha
from .recovery import check_output

EXTRA=['--worker-extension-cls','fault_injection.b3.service_worker.ServiceExtension',
       '--middleware','dcatpfi_tools.service_native.Middleware']


def original_args(plain,enabled):
    check(plain[:2]==['vllm','serve'] and not any(v in plain for v in EXTRA)
          and plain+EXTRA==enabled,'SERVE_ARGUMENTS')


def compare(plain,native):
    def load(rev):
        root=Path('.codex-tmp/dcat-blue-1215-service-'+rev)
        data,hashes,manifest=read_archive(root)
        reviewed=read(OUTPUT/(rev+'-review.json'))
        check(manifest['archive']==reviewed['archive'] and reviewed['guard_ended'] and
              reviewed['release']['removed'] and reviewed['release']['exit']==0 and
              reviewed['no_process_after']==[2,5] and reviewed['device']['result']=='FINISHED','RELEASE')
        def get(k):
            return json.loads(data['device/'+k+'.json'])
        log=data['device/trial.log'].decode('utf-8','replace')
        resources={kind:[int(n) for n in re.findall(r'(\d+) leaked '+kind+r' objects',log)]
                   for kind in ('shared_memory','semaphore')}
        check(get('listener')['business_status']==404 and not get('listener')['measure'],'CONTROL')
        return get,reviewed,resources,hashes
    a,x,wx,hx=load(plain)
    b,y,wy,hy=load(native)
    check(x['device']['image']==y['device']['image'] and x['model']==y['model'] and
          x['release']['reason']=='plain' and y['release']['reason']=='completed','DEPLOYMENT')
    original_args(a('completed')['argv'],b('identity')['entry'])
    check(x['plain_preflight']['delta']==EXTRA and not x['plain_preflight']['plugin'] and
          y['native_preflight']['plugin'] and not y['native_preflight']['measure'],'DELTA')
    def check_case(l,r):
        base=a(l)
        idle=b(r)
        observation=check_output(base,idle,b('initial')['identity'],y['device']['image'],development=True)
        return dict(choices=len(base['tokens']),same_text=not observation['off_text_difference'],
                    same_tokens=not observation['off_token_difference'],
                    original_sha256=hx['device/'+l+'.json'],enabled_sha256=hy['device/'+r+'.json'])
    def frames(get):
        stream=get('stream')['frames']
        check(stream[-1]=='DONE' and len(get('cancel')['frames'])==1,'STREAM')
        choices=[c for item in stream[:-1] for c in item['choices']]
        return [v for c in choices for v in c.get('token_ids') or []],''.join(c['text'] or '' for c in choices)
    left,right=frames(a),frames(b)
    check(len(left[0])==len(right[0])==8,'STREAM_TOKENS')
    check(x['chat']['applicable']==y['chat']['applicable'],'CHAT_APPLICABILITY')
    chat=None
    if x['chat']['applicable']:
        def response(get):
            doc=get('chat')
            check(doc['usage']['completion_tokens']>0,'CHAT')
            message=doc['choices'][0]['message']
            check(message['role']=='assistant','CHAT_ROLE')
            return message.get('content'),message.get('reasoning')
        chat=response(a)==response(b)
    multi=y['profiles'][0]['profile']=='v41-tp2-ep2' and y['profiles'][0]['capacity']>1
    if __package__ == 'replay':
        from service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, ROLE_BUILDS, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, REPLAY_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, RANGE_BUILDS, DESTINATION_WHEEL, MASS_WHEEL
    else:
        from ..service_trial21 import REPLAY_OUTPUT_WHEEL, OUTPUT_BUILDS, ROLE_BUILDS, SWA_WHEEL, ALIAS_WHEEL, CACHE_WHEEL, JOINT_WHEEL, KEY_WHEEL, MLP_WHEEL, MOE_WHEEL, TAIL_WHEEL, REPLAY_WHEEL, GATE_WHEEL, VOCAB_WHEEL, ORDER_WHEEL, OUTPUT_WHEEL, SAMPLING_WHEEL, RANGE_WHEEL, RANGE_V41_WHEEL, RANGE_BUILDS, DESTINATION_WHEEL, MASS_WHEEL
    roles=y['build']['sha256'] in ROLE_BUILDS
    rotary_only=y['build']['sha256']==SWA_WHEEL
    long_role=roles and multi and {x['primitive'] for x in y['validated']}=={'position_clip'}
    first=('position_clip' if long_role else 'norm_output' if roles else 'shared_int8' if multi else 'requant_scale')
    if y['build']['sha256']==JOINT_WHEEL or (multi and y['build']['sha256']==KEY_WHEEL):
        check(multi and {x['primitive'] for x in y['validated']}==
              {'key_post_int4','alias_lost_update','misdirect_k'},'JOINT_ONLY')
        candidates=[x['primitive'] for x in y['validated'] if x['mode']=='dcat']
        first=min(candidates,key=lambda x:b('attempt-0/'+x+'-dcat/base')['started'])
    if y['build']['sha256']==CACHE_WHEEL or (not multi and y['build']['sha256']==KEY_WHEEL):
        first='key_post_int4'
        check(y['profiles'][0]['profile']=='q4-tp2' and
              {step['primitive'] for step in y['validated']}=={first,'misdirect_k'},'CACHE_ONLY')
    if y['build']['sha256']==ALIAS_WHEEL:
        first='alias_lost_update'
        check(y['profiles'][0]['profile']=='q4-tp2' and
              {step['primitive'] for step in y['validated']}=={first},'ALIAS_ONLY')
    sampling=y['build']['sha256']==SAMPLING_WHEEL
    if sampling:
        first='exponential_noise' if multi else 'repeat_counter'
        check({step['primitive'] for step in y['validated']}=={first},'SAMPLING_ONLY')
    if y['build']['sha256'] in OUTPUT_BUILDS:
        first='output_inf'
        check({step['primitive'] for step in y['validated']}=={first},'OUTPUT_ONLY')
    if y['build']['sha256'] in RANGE_BUILDS:
        first='full_k_cancellation'
        check(multi==(y['build']['sha256']==RANGE_V41_WHEEL) and
              {step['primitive'] for step in y['validated']}=={first},'RANGE_ONLY')
    if y['build']['sha256']==ORDER_WHEEL:
        first='reverse_bf16'
        check({step['primitive'] for step in y['validated']}=={first},'ORDER_ONLY')
    if y['build']['sha256']==VOCAB_WHEEL:
        first='vocabulary_int8'
        check({step['primitive'] for step in y['validated']}=={first},'VOCAB_ONLY')
    if y['build']['sha256']==GATE_WHEEL:
        first='gate_precision'
        check({step['primitive'] for step in y['validated']}=={first},'GATE_ONLY')
    if y['build']['sha256']==TAIL_WHEEL:
        first='tail_column'
        check({step['primitive'] for step in y['validated']}=={first},'TAIL_ONLY')
    if y['build']['sha256']==MASS_WHEEL:
        first='first_key_mass'
        check({step['primitive'] for step in y['validated']}=={first},'KEY_MASS_ONLY')
    if y['build']['sha256']==DESTINATION_WHEEL:
        first='attention_residual'
        check({step['primitive'] for step in y['validated']}=={first},'DESTINATION_ONLY')
    if y['build']['sha256']==MLP_WHEEL:
        first='mlp_rows'
        check({step['primitive'] for step in y['validated']}=={first},'MLP_ONLY')
    if y['build']['sha256'] in (MOE_WHEEL,REPLAY_WHEEL):
        first='expert_overflow'
        check({step['primitive'] for step in y['validated']}=={first,'router_round'},'MOE_ONLY')
    if rotary_only:
        first='position_clip' if long_role else 'previous_position'
        check(multi and {x['primitive'] for x in y['validated']}=={first},'SWA_ONLY')
    base='attempt-0/'+first+'-dcat/base'
    if sampling:
        if __package__ == 'replay':
            from service_trial21 import sampling_checks
        else:
            from ..service_trial21 import sampling_checks
        sample_control='attempt-0/'+first+'-dcat/greedy-control'
        sampling_checks().request(b(sample_control),greedy=True)
        check(b(sample_control)['ended']<=b(base)['started'],'SAMPLING_CONTROL_ORDER')
        base=sample_control
    if multi:
        check(b('before-grant')['ended']<=b(base)['started'],
              'IDLE_CONTROL_ORDER')
    long_comparison={}
    if long_role:
        if __package__ == 'replay':
            from service_trial21 import text_waves
        else:
            from ..service_trial21 import text_waves
        check(all(a('long-control-'+str(i))['prompts']==batch for i,batch in enumerate(text_waves())),
              'LONG_CONTROL_INPUT')
        long_comparison['mixed_long']=check_case('long-control-3',base)
    return dict(**long_comparison,original=x['archive'],enabled=y['archive'],image=x['device']['image'],model=x['model'],
                original_cli=a('completed')['argv'],added_arguments=EXTRA,stacks='separate fresh containers',
                warm=check_case('warm-up','warm-up'),idle=check_case('baseline','before-grant' if multi else base),
                same_stream_token_ids=left[0]==right[0],same_stream_text=left[1]==right[1],cancelled=True,
                same_chat=chat,warning_counts=dict(original=wx,enabled=wy),same_warnings=wx==wy,
                control_absent_before_install=x['release']['removed'],socket_removed=y['release']['removed'],
                stream_sha256=[h['device/stream.json'] for h in (hx,hy)],
                release_sha256=[h['device/release.json'] for h in (hx,hy)],
                qualification_granted=False)


def count(blob,shape):
    data=np.frombuffer(blob,dtype='<u2')
    check(len(shape)==2 and len(data)==shape[0]*shape[1] and min(shape)>0,'BF16_SHAPE')
    special=data[(data & 0x7f80)==0x7f80]
    return dict(nan=int(np.count_nonzero(special & 127)),
                pos_inf=int(np.count_nonzero(special==0x7f80)),
                neg_inf=int(np.count_nonzero(special==0xff80)))


def report(formal):
    joined=read(OUTPUT/(formal+'-join.json'))
    tag=joined['measured']
    base=Path('.codex-tmp/dcat-blue-1215-service-'+tag)
    files,hashes,meta=read_archive(base)
    check(meta['archive']==joined['measurement_archive'] and not joined['qualification_granted'],'ORIGINAL')
    def doc(k):
        return json.loads(files['device/'+k+'.json'])
    group=[str(x['rank']) for x in doc('initial')['identity']]
    check(set(group)==joined['measured_logits'].keys(),'RANKS')
    indices={}
    for rank in group:
        idx='device/logits-rank-'+rank+'/index.jsonl'
        check(hashes[idx]==joined['measured_logits'][rank]['index'],'INDEX')
        indices[rank]=[json.loads(x) for x in files[idx].splitlines()]
    rows={}
    for rank,entries in indices.items():
        for i,x in enumerate(entries,1):
            path=f'device/logits-rank-{rank}/{i:05d}.bin'
            check(i==x['step'] and x['dtype']=='torch.bfloat16' and x['sha256']==hashes[path],'TENSOR')
            rows[path]=x
    found={}
    positions={}
    proxy=set(joined['variants'])=={'projection.nonfinite'}
    if proxy:
        import importlib.util
        if __package__ == 'replay':
            from service_trial21 import OUTPUT_WHEEL
        else:
            from ..service_trial21 import OUTPUT_WHEEL
        check(joined['artifact']==OUTPUT_WHEEL,'OUTPUT_TRACE_ARTIFACT')
        spec=importlib.util.spec_from_file_location('output_trace',Path(__file__).resolve().parents[1]/'output_trace.py')
        trace=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(trace)
    with tarfile.open(base/'evidence.tar.gz','r|gz') as tar:
        for entry in tar:
            if entry.name in rows:
                raw=tar.extractfile(entry).read()
                check(sha(raw)==hashes[entry.name],'TENSOR_SHA')
                found[entry.name]=count(raw,rows[entry.name]['shape'])
                if proxy:
                    positions[entry.name]=trace.locations(raw,rows[entry.name]['shape'])
    check(rows.keys()==found.keys(),'COVERAGE')
    ranges={}
    for row,case in joined['variants'].items():
        folder='attempt-0/'+case['recipe']['mode']+'-dcat/'
        def boundary(label):
            query=doc(folder+label)
            check([str(r['rank']) for r in query['ranks']]==group,'MEMBERS')
            traces=[r['value']['trace'] for r in query['ranks']]
            check(all(v and v['calls']==traces[0]['calls'] and not v['dropped']
                      and not v['failed'] for v in traces),'BOUNDARY')
            return traces[0]['calls']
        a,b=boundary('query-3'),boundary('idle')
        check(0<a<b and doc(folder+'close')['recovery_proven'] and doc(folder+'result')['audit'],'CLEAN')
        ranges[row]=dict(first=a+1,last=b,restored=hashes['device/'+folder+'restored.json'],
                         rows_per_call=[x['shape'][0] for x in indices[group[0]][a:b]],
                         nonfinite={k:v for k,v in found.items() if a<int(Path(k).stem)<=b and any(v.values())})
    more={}
    if proxy:
        more['output_proof']=trace.audit(indices,positions,lambda k:doc(folder+k))
    if set(joined['variants'])=={'matmul.accumulation_range'}:
        if __package__ == 'replay':
            from service_trial21 import RANGE_WHEEL, range_checks
        else:
            from ..service_trial21 import RANGE_WHEEL, range_checks
        check(joined['artifact']==RANGE_WHEEL,'RANGE_TRACE_ARTIFACT')
        more['range_proof']=range_checks().logits(indices,found,lambda k:doc(folder+k))
    return dict(archive=meta['archive'],traces=joined['measured_logits'],**more,
                same_indices=all(o==indices[group[0]] for o in indices.values()),
                nonfinite_tensors={k:v for k,v in found.items() if any(v.values())},
                post_clean=ranges,formal_logits=False,qualification_granted=False,
                scope='Isolated step captures only. Chunked prefills and scheduler reordering prevent choice-level alignment.')
