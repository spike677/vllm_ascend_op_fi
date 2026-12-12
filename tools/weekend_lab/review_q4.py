"""Check per-rank writer -> live view -> reader joins before reporting any Qwen4 hits."""
import sys,json,math
from archive import BASE,sha
from independent_weekend_matrix import P
from p3_live_checks import audit_members

def check_steps(events):
    indexed={}
    for event in events:
        key=event['step'],event['kind']
        assert key not in indexed,key
        indexed[key]=event
    active=[e for e in events if e['kind']=='scheduled']
    assert len(active)==4 and len({e['request'] for e in active})==1 and active[0]['request']
    req=active[0]['request']
    for step in range(1,5):
        assert all(e['request']==req for e in events if e['step']==step)
        n=indexed[step,'scheduled']['tokens']
        i=indexed[step,'index_write'];m=indexed[step,'gbsa'];l=indexed[step,'lightning']
        assert m['logical']==i['logical'] and m['rows']==i['rows']==[0]*n
        assert len(m['slots'])==n and m['slots']==[m['blocks'][p//m['page']]*m['page']+p%m['page'] for p in m['logical']]
        assert m['selected']==l['selected']
        if 'compact' in m or (step,'selection') in indexed:assert m['compact']==indexed[step,'selection']['compact']
        assert not l['fused']
        ratio=i['ratio'];ring=i['raw_shape'][1];width=i['compressed_shape'][1]
        assert ring==ratio and len(i['compressed_slots'])==len(i['raw_slots'])==n
        assert i['logical']==list(range(i['logical'][0],i['logical'][0]+n))
        if step>1:assert i['logical'][0]==indexed[step-1,'index_write']['logical'][-1]+1
        for j,(pos,raw,compressed) in enumerate(zip(i['logical'],i['raw_slots'],i['compressed_slots'])):
            assert raw==(i['raw_blocks'][0]*ring+pos%ring if j>=n-ring else -1)
            if (pos+1)%ratio:
                assert compressed==-1
            else:
                block,offset=divmod(pos//ratio,width)
                assert 0<=compressed<i['compressed_shape'][0]*width and compressed%width==offset
                # Only the first 8 physical blocks are present in the event.
                if block<len(i['compressed_blocks']):
                    assert compressed//width==i['compressed_blocks'][block]
        if (step,'topk') in indexed:assert indexed[step,'gate']['after']==indexed[step,'topk']['scores']
    return indexed

def join(events,mode):
    x=check_steps(events)
    if mode=='control':return dict(control=True)
    if mode in ('value','key'):
        m=x[1,'gbsa'];s=x[1,'store'];a=m['fields'][mode]
        assert m['k']==s['k'] and m['v']==s['v'] and s['slot']==m['slots'][-1]
        assert s['source']==s['written'] and s['written'][int(mode=='value')]==a['before']['sha']
        assert x[1,'selection']['compact']==m['compact']
        return dict(changed=a['before']['sha']!=a['after']['sha'],layer=m['layer'],reader='QSA._dispatch_qsa/GBSA',slot=s['slot'],writer='do_kv_cache_update',consumer_output=m['output']['sha'])
    if mode=='compressed':
        l=x[1,'lightning'];i=x[1,'index_write'];s=x[1,'selection'];m=x[1,'gbsa']
        assert x[1,'compression']['ptr']==l['cache'] and s['compact']==m['compact']
        slot=l['fields']['block']*i['compressed_shape'][1]
        assert slot in i['compressed_slots']
        a=l['fields']['key']
        return dict(changed=a['before']['sha']!=a['after']['sha'],slot=slot,layer=i['layer'],reader='LightningIndexerV2 -> GBSA',ratio=i['ratio'],selected=s['compact']['sha'])
    if mode=='raw':
        a=x[1,'ring'];i=x[1,'index_write']
        assert i['raw_slots'][-1]==a['slot'] and a['position_before']==a['position_after']
        if a['position_before'] is None:assert i['raw_shape'][-1]==128 and a['fields']['before']['shape']==[1,128]
        assert i['logical'][-1]%i['ratio']!=i['ratio']-1
        e=x[2,'compression'];assert x[2,'lightning']['cache']==e['ptr']
        assert e['slot'] in x[2,'index_write']['compressed_slots']
        return dict(changed=a['fields']['before']['sha']!=a['fields']['after']['sha'],slot=a['slot'],layer=i['layer'],position_words='ABSENT' if a['position_before'] is None else 'UNCHANGED',
            reader='next-step compression -> LightningIndexerV2',compressed_slot=e['slot'],compressed_sha=e['sha'])
    if mode in ('conv','ssm'):
        a=x[1,'gdn'];b=x[2,'gdn'];j=int(mode=='ssm')
        assert a['slot']==b['slot'] and a['layer']==b['layer']
        assert a['after'][j]==b['before'][j]==b['injection'][mode]['before']
        y=b['injection'][mode]
        return dict(changed=y['before']['sha']!=y['after']['sha'],slot=a['slot'],layer=a['layer'],reader='GDN._forward_core decode',after=b['after'][j]['sha'],output=b['output']['sha'])
    assert mode=='router'
    a=x[1,'gate'];b=x[1,'topk'];d=x[1,'dispatch']
    assert b['indices']==d['indices'] and b['weights']==d['weights'] and d['rows']==x[1,'scheduled']['tokens']
    for t in range(1,5):
        gate=x[t,'gate'];top=x[t,'topk'];dispatch=x[t,'dispatch']
        assert gate['layer']==a['layer'] and gate['after']==top['scores']
        assert top['indices']==dispatch['indices'] and top['weights']==dispatch['weights']
        assert dispatch['rows']==x[t,'scheduled']['tokens']==top['indices']['shape'][0]
        assert dispatch['routed']==x[t,'routed']['output']
    return dict(experts_first_row=b['ids'],scores_shape=a['after']['shape'],joined_steps=4,changed=a['before']['sha']!=a['after']['sha'],layer=a['layer'],producer=a['producer'],reader=x[1,'routed']['reader'],dispatch_rows=d['rows'],topk=b['indices']['sha'],routed=d['routed']['sha'])

def review(label):
    root=BASE/('dcat-blue-'+label)
    def read(k):return json.loads((root/(k+'.json')).read_bytes())
    assert read('state')['closed']
    for path,h in read('SHA256SUMS').items():assert sha((root/path).read_bytes())==h,path
    rows=[];controls={}
    for mode in ('control','value','key','compressed','raw','conv','ssm','router'):
        if not (root/(mode+'-result.json')).is_file():continue
        a=read(mode+'-result');reset=read(mode+'-reset')
        for audit in (a['audit'],reset['audit_before'],reset['audit_after']):audit_members(audit,(0,1))
        rec=dict(mode=mode,api_ok=a['restored'],exact=a.get('exact',a['restored']),ranks=[])
        if label!='q4-1212-s1':
            references=[read('baseline-%d-output'%j)['choices'] for j in range(3)]
            produced=read(mode+'-output')['choices']
            restored=read(mode+'-health-output')['choices']
            for choices in references+[restored]:
                assert len(choices)==1
                scores=choices[0]['logprobs']['token_logprobs']
                assert len(scores)==4 and all(math.isfinite(v) for v in scores)
            assert all(ref==references[0] for ref in references)==a['stable']
            assert (restored==references[0])==a['exact']
            assert rec['api_ok'] and not a['qualification_granted']
            rec.update(stable=a['stable'],baseline_text=[c[0]['text'] for c in references],
                       fault_text=produced[0]['text'],health_text=restored[0]['text'])
        rows.append(rec)
        for r in read(mode+'-events'):
            rank=r['rank']
            z,=[t['value'] for t in reset['reset'] if t['rank']==rank]
            assert r['pins']==0 and r['boot']==z['boot_id']==a['boots'][str(rank)]
            assert z['request_state_resolved'] and z['evidence']['all_views_zero_verified'] and z['evidence']['prefix_invalidated']
            assert not z['evidence']['old_snapshot_written']
            summary=dict(rank=rank,verified_views=z['evidence']['views'],steps=len(r['events']),wrote=r['wrote'])
            rec['ranks'].append(summary)
            try:
                v=join(r['events'],mode);summary.update(v)
                if mode=='control':controls[rank]=check_steps(r['events'])
                if mode=='router':
                    summary['first_row_control']=controls[rank][1,'topk']['ids']
                    summary['topk_differs_from_control']=v['topk']!=controls[rank][1,'topk']['indices']['sha']
                if mode=='raw':
                    summary['next_group_changed']=v['compressed_sha']!=controls[rank][2,'compression']['sha']
                if mode in ('key','value','ssm','conv'):
                    k=(1,'gbsa') if mode in ('key','value') else (2,'gdn')
                    summary['reader_output_differs']=v.get('consumer_output',v.get('output'))!=controls[rank][k]['output']['sha']
                if mode!='control':
                    assert r['wrote'] and summary['changed']
                if label!='q4-1212-s1':summary['selected_group_zero']=0 in check_steps(r['events'])[1,'selection']['last']
                if mode=='compressed':summary['selection_differs_from_control']=v['selected']!=controls[rank][1,'selection']['compact']['sha']
            except (AssertionError,KeyError,TypeError) as err:
                summary['unresolved']=type(err).__name__+':'+str(err)
        assert sorted(x['rank'] for x in rec['ranks'])==[0,1]
    out=dict(label=label,manifest=sha((root/'SHA256SUMS.json').read_bytes()),state=read('state'),modes=rows,qualification_granted=False)
    (P/(label+'-review.json')).write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print([(r['mode'],r['api_ok'],[x.get('unresolved',x.get('changed')) for x in r['ranks']]) for r in rows])
if __name__=='__main__':review(sys.argv[1])
