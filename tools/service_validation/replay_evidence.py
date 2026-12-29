"""Offline and installed A2 evidence checks for the private key-mass replay."""
import math

NAME='b3.row28.attention_denominator_proxy'
PUBLIC='attention.denominator_proxy'
ROLE='attention_key_mass'
MODE='first_key_mass'
Q_READER='qsa.gate.o_proj'
V_READER='mla.inverse_rotary.project'
Q_READS={'aten::mul','vllm::qwen4_exp_ascend_qsa_sigmoid_mul_'}
V_READS={'inverse_partial_rotary'}
Q_PRODUCERS={'gbsa','gbsa_union'}
V_PRODUCERS={'mla_swa'}

# Source hashes independently compared with each image before the trial.
Q_SOURCES={
    'vllm_ascend.models.qwen4_exp.input_adapter': 'bdda88340c7918236214e1d63fed58f90ad5e32cbe32fa671f9394b10c19bc10',
    'vllm.model_executor.models.qwen3_next': '283ab0fae113d8521801ad8920138b6f91bc512d2f7ababfd84362136c139a7b',
    'vllm_ascend.models.qwen4_exp.capabilities': '6f1130d47747a4db8909a955fdbcf1d4ac586e7b0f5709c426a7b5b35ece434d',
    'vllm_ascend.device.hardware_profile': '9be7cc39920838a438ffc06535462a047ca9fcad2c01fc7de928069210721125',
    'vllm.models.qwen4_exp.amd.qsa': 'e370279369fdcda929ccd92b0b5bc88d463e1790f52c17b3e2b0437221939389',
    'vllm_ascend.models.qwen4_exp.gbsa': '4e073f6548df93ca4a552121f36f313c20556e423a9cc448009b80fba005dc38',
    'vllm_ascend.models.qwen4_exp.attention_dispatch': 'ae41a90fb1837993d0393d99c59d0eb2ca44e512b94b767892f92e46de7b39a0',
    'vllm_ascend.models.qwen4_exp.gbsa_union':'01b561d26b6ecc5d931f6588c887613e4060f2361f324b88c1caf2c7c439bfda',
    'vllm_ascend.ops.gbsa':'95916bcc0a106b8d5369592c2f4f342ce616262bb58a7a86862f48def34daf74',
    'vllm_ascend.ops.triton.qwen4_exp.gbsa_input_preparation':'a3d31d0cedb79f36cc948957df1192c7193fd436e197a7d70a8d546c3c1c7c90',
}
V_SOURCES={
    'vllm_ascend.models.deepseek_v41.model': '3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1',
    'vllm_ascend.attention.dsa_v41': '9ac07cd6f9643efb032c414df6a06fdd8763942e6a73f44907101a303fd17579',
    'vllm_ascend.device.device_op':'2a2512595a08b1fd58f69772cf3cc830c0b62f702365f80160c7fa6df3981a5d',
}


def require(condition,code):
    if not condition:
        raise ValueError('REPLAY_'+code)


def digest(x):
    return isinstance(x,str) and len(x)==64 and all(c in '0123456789abcdef' for c in x)


def layer(micro):
    return 'language_model.model.layers.'+('0' if micro else '3')+'.self_attn'


def recipe_check(recipe):
    micro=recipe['consumer']==V_READER
    require(recipe['name']==NAME and recipe['role']==ROLE and recipe['row']==28
            and recipe['mode']==recipe['handler']==MODE and recipe['scope']==layer(micro)
            and recipe['semantic_version']=='3.0.0' and type(recipe['gain']) is int
            and recipe['gain']==4 and recipe['consumer'] in (Q_READER,V_READER),'RECIPE')
    return micro


def site_check(group,micro,*,permit=None):
    require(set(group)=={'0','1'},'TP2')
    n,d=(32,512) if micro else (8,256)
    route=group['0']['dispatch']
    require(route['sources']==(V_SOURCES if micro else Q_SOURCES) and route['group']==[0,1]
            and route['model']==('v41' if micro else 'q4') and route['unsharded_tokens'] is True
            and route['consumer']==(V_READER if micro else Q_READER) and route['sinks'] is micro
            and route['first_eligible_row'] is True and route['group_size']==4
            and route['dim']==d and route['heads']==n*2,'ROUTE')
    if micro:
        require(route['window']>4,'SWA_WINDOW')
    else:
        require(route['qsa']=='41dcfe193e562b4b2f93b2f93ea14e6d396322a93ee71281c7b0f583d9f4179f'
                and type(route['hot']) is bool and type(route['parent_fused']) is bool,'QSA')
    for rank,s in group.items():
        i=int(rank)
        if permit is None:
            require(not s.get('permit') and s.get('reason')=='ValueError SERVICE_READ_ONLY','DISCOVERY')
        else:
            require(digest(permit) and s.get('permit')==permit and not s.get('reason'),'PERMIT')
        params=s['operands']
        require(s['method']==('V41Replay' if micro else 'Q4Replay') and s['role']==ROLE
                and s['site']==layer(micro) and s['dispatch']==route and digest(s['witness'])
                and s['replica'] is None and params['heads']==n and params['head_dim']==d
                and params['layer'] and params['source']==('DeepseekV41Attention' if micro else 'AscendQwen4ExpQSAAttention')
                and s['ownership']['reader_heads' if micro else 'q']==[i*n,(i+1)*n],'LOCAL_QUERY')
        if not micro:
            kv=route['kv_heads']
            start=i*kv//2
            require(kv>0 and params['kv']==max(kv//2,1)
                    and s['ownership']['kv']==[start,start+params['kv']],'LOCAL_KV')


def totals(rpt,micro):
    c=rpt['attempts']
    calls=rpt['deliveries']
    sources=rpt['producers']
    require(rpt['role']==ROLE and rpt['mode']==MODE and rpt['gain']==4 and not rpt['persistent_writes']
            and rpt['reader']==(V_READER if micro else Q_READER)
            and not any(rpt[k] for k in ('padding','missing','rejected','first_failure'))
            and not c['failed'] and c['attempts']==c['consumed']==c['hits']+c['skips']
            and c['skips']==rpt['skipped'].get('NO_ELIGIBLE_REPLAY',0)
            and c['hits']==sum(calls.values())==sum(rpt['batches'].values())
            and set(calls)<=(V_READS if micro else Q_READS)
            and set(sources)<=(V_PRODUCERS if micro else Q_PRODUCERS)
            and all(type(v) is int and v>0 for v in (*calls.values(),*sources.values()))
            and sum(sources.values())>=c['hits'] and digest(rpt['membership_sha256']),'DELIVERIES')


def wave(reports,previous,*,micro):
    require(set(reports)==set(previous)=={0,1},'MEMBERS')
    rows={}
    for rank,rpt in reports.items():
        totals(rpt,micro)
        old=previous[rank]
        hits=rpt['attempts']['hits']-old.get('attempts',{}).get('hits',0)
        prior=old.get('deliveries',{})
        change={name:count-prior.get(name,0) for name,count in rpt['deliveries'].items()}
        require(set(prior)<=set(change) and all(n>=0 for n in change.values()) and
                sum(change.values())==hits>0,'NOT_CONTINUOUS')
        rows[rank]=dict(calls=change,hits=hits,consumed=hits,membership=rpt['membership_sha256'])
    require(rows[0]==rows[1] and reports[0]['batches']==reports[1]['batches']
            and reports[0]['producers']==reports[1]['producers'],'ALIGNMENT')
    return dict(verified=True,by_rank=rows,kernel_modified=False,cache_written=False)


def samples(recipe,records):
    micro=recipe_check(recipe)
    results={}
    for key,r in records.items():
        detail=r['detail']
        m=detail['metrics']
        spans=m['spans']
        require(detail['code']=='CHANGED' and m['reader'] in (V_READS if micro else Q_READS)
                and m['projection']==('_project_output' if micro else 'o_proj')
                and all(digest(x) for x in (r['output'],m['source'],m['used'],*r['per_request_output']))
                and r['output']==m['after'] and m['source']!=m['used'] and r['source']==m['source']
                and len(spans)==len(r['per_request_output']) and spans[0][0]==0
                and all(a<b for a,b in spans) and all(x[1]==y[0] for x,y in zip(spans,spans[1:]))
                and key==str(len(spans))+('-single' if spans[-1][1]==len(spans) else '-multi'),'PASSAGE')
        seen=set()
        changed=written=0
        for row in m['rows']:
            slot=row['request']
            require(type(slot) is int and 0<=slot<len(spans) and slot not in seen,'SLOT')
            seen.add(slot)
            start,end=spans[slot]
            group=recipe['gain']
            require(row['producer'] in (V_PRODUCERS if micro else Q_PRODUCERS)
                    and row['group']==group and row['sink_once'] is micro
                    and start<=row['row']<end and row['row']-start<=group
                    and row['position']>=group and row['keys']<=row['position']+1
                    and digest(row['order_sha256']) and digest(row['pages_sha256']),'POSITION')
            if 'skip' in row:
                require(row['skip'] in ('ONE_GROUP','NO_REPLAY_DELTA'),'SKIP')
                continue
            ids=row['first_keys']
            require(len(ids)==len(set(ids))==group<row['keys'] and min(ids)>=0 and max(ids)<=row['position']
                    and row['scale']>0 and math.isfinite(row['scale'])
                    and 0<row['denominator_heads']<=row['heads']==(32 if micro else 8)
                    and all(digest(row[k]) for k in ('query','key','value','native','normal','fault',
                        'normalizer','replayed','numerator','fault_normalizer','sink_mass','maximum'))
                    and row['fault'] not in (row['native'],row['normal'])
                    and row['normalizer']!=row['fault_normalizer']
                    and (not micro or row['key']==row['value']),'KEY_MASS')
            a,b,c=[row[x] for x in ('normal_to_native','replay_to_normal','replay_to_native')]
            require(0<=a['l1']<b['l1'] and b['count']>0 and c['count']>0 and c['l1']>0 and
                    all(math.isfinite(d['l1']) and d['maximum']>=0 for d in (a,b,c)),'DELTAS')
            changed+=c['count']
            written+=1
        require(m['changed']==changed>0 and m['changed_rows']==written>0,'CHANGED')
        results[key]=dict(m,step=r['step'])
    require(any(len(v['spans'])>1 and len(v['spans'])==v['changed_rows'] for v in results.values()),
            'MULTIPLE')
    return results


def cross_samples(measured):
    require(set(measured)=={'0','1'} and measured['0'].keys()==measured['1'].keys(),'RANKS')
    for key,a in measured['0'].items():
        b=measured['1'][key]
        require(all(a[k]==b[k] for k in ('step','reader','spans','projection')),'SAME_STEP')
        fields=('row','request','position','group','producer','sink_once')
        require([[row[f] for f in fields] for row in a['rows']]==
                [[row[f] for f in fields] for row in b['rows']],'SAME_QUERY')
