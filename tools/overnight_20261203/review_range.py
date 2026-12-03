"""Read originals; separate measured range behavior from product qualification."""
import argparse,hashlib,json,math,tarfile
from collections import Counter
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(response):return [{k:r.get(k) for k in ('text','message','logprobs','token_ids','finish_reason')} for r in response['choices']]
def segmented_lines(chunks):
    pending=b''
    for chunk in chunks:
        parts=(pending+chunk).split(b'\n');pending=parts.pop()
        yield from parts
    if pending:raise ValueError('EVIDENCE_JSONL_TRUNCATED')

def archived_snapshots(path):
    snapshots={0:[],1:[]}
    with tarfile.open(path) as t:
        segments=[json.loads(x) for x in t.extractfile('segments.jsonl').read().splitlines()]
        records=[json.loads(x) for x in t.extractfile('records.jsonl').read().splitlines()]
        for rank in snapshots:
            selected=sorted((s for s in segments if s['rank']==rank),key=lambda s:s['segment'])
            if [s['segment'] for s in selected]!=list(range(len(selected))):raise ValueError('EVIDENCE_SEGMENT_GAP')
            expected=sorted((r for r in records if r['rank']==rank),key=lambda r:r['ordinal'])
            def chunks():
                for s in selected:
                    raw=t.extractfile(s['path']).read()
                    if len(raw)!=s['bytes'] or hashlib.sha256(raw).hexdigest()!=s['sha256']:raise ValueError('EVIDENCE_SEGMENT_SHA')
                    yield raw
            count=0
            for count,raw in enumerate(segmented_lines(chunks()),1):
                if count>len(expected):raise ValueError('EVIDENCE_EXTRA_RECORD')
                ref=expected[count-1]
                if len(raw)!=ref['bytes'] or hashlib.sha256(raw).hexdigest()!=ref['sha256']:raise ValueError('EVIDENCE_RECORD_SHA')
                row=json.loads(raw);s=row.get('response',{}).get('provider_state')
                if s and row.get('action')=='query':snapshots[rank].append(s)
                if isinstance(row.get('evidence'),dict) and row.get('request_id'):
                    snapshots[rank].append({'_request_evidence':row['evidence']})
            if count!=len(expected):raise ValueError('EVIDENCE_MISSING_RECORD')
    return snapshots
def batch_controls(document):
    """Independent per-ordinal comparison of the three concurrent control groups."""
    count=document['scenario']['concurrency']
    def indexed(key):
        rows=document.get(key,[])
        mapping={r.get('index'):r for r in rows}
        if len(rows)!=count or len(mapping)!=count or set(mapping)!=set(range(count)):
            raise ValueError('BATCH_CONTROL_GROUP_INCOMPLETE:'+key)
        if key!='fault' and any('response' not in r for r in mapping.values()):
            raise ValueError('BATCH_CONTROL_RESPONSE_MISSING:'+key)
        return mapping
    baseline=indexed('baseline_batch');repeat=indexed('baseline_batch_repeat')
    off=indexed('off_batch')
    same=lambda left:all(norm(left[i]['response'])==norm(baseline[i]['response']) for i in range(count))
    if document.get('status')=='STRUCTURED_ENABLE_REFUSAL' and document.get('enable',{}).get('exit_code')==4:
        if document.get('fault'):raise ValueError('BATCH_FAULT_RESPONSES_AFTER_ENABLE_REFUSAL')
        return dict(baseline_exact=same(repeat),off_exact=same(off),effects=[])
    fault=indexed('fault')
    return dict(baseline_exact=same(repeat),off_exact=same(off),
                effects=[norm(fault[i]['response'])!=norm(baseline[i]['response'])
                         if 'response' in fault[i] else None for i in range(count)])


def review(path):
    d=json.loads(path.read_bytes());issues=[];result=dict(mechanism=d['mechanism'],scenario=d['scenario']['name'],
        source=str(path),sha256=sha(path),observed_status=d['status'],qualification_granted=False)
    if 'ended_at' not in d:return dict(result,review='IN_PROGRESS')
    if d.get('status')=='STRUCTURED_ENABLE_REFUSAL':
        reply=d.get('enable',{});rows=reply.get('refusals',[]);audit=d.get('audit',[])
        result['observation_kind']='STRUCTURED_REFUSAL_NO_INJECTION'
        result['refusal_codes']=reply.get('refusal_codes',[])
        result['refusals']=rows
        if (reply.get('exit_code')!=4 or not result['refusal_codes'] or d.get('fault')
                or sorted(r.get('rank',-1) for r in rows)!=[0,1]
                or any(r.get('code') not in result['refusal_codes'] for r in rows)):
            issues.append('STRUCTURED_REFUSAL_RANK_PROOF_INCOMPLETE')
        if (sorted(r.get('rank',-1) for r in audit)!=[0,1]
                or any(r.get(k)!=0 for r in audit for k in ('leases','owners','bindings','wrappers'))
                or d.get('readiness_after_clean',{}).get('ready') is not True
                or d.get('readiness_after_clean',{}).get('recovery_required') is not False):
            issues.append('REFUSAL_CLEAN_SERVICE_UNPROVEN')
    if d.get('stop_service'):issues.append('SERVICE_ISOLATED:'+d.get('recovery_error','UNSPECIFIED'))
    fault=[r['response'] for r in d.get('fault',[]) if 'response' in r]
    result['effects']=[norm(r)!=norm(d['baseline']) for r in fault]
    result['usage']=[r.get('usage') for r in fault]
    batch=None
    if d.get('profile')=='b8' and d['scenario']['concurrency']>1:
        try:
            batch=batch_controls(d);result['effects']=batch['effects']
            result['concurrent_baseline_exact']=batch['baseline_exact']
            result['effect_comparison']='MATCHED_CONCURRENT_REQUEST_ORDINAL'
            if not batch['baseline_exact']:
                issues.append('BATCH_BASELINE_NOT_REPRODUCIBLE')
                result['effect_comparison']='CONCURRENT_BASELINE_UNSTABLE_NO_CAUSAL_CLAIM'
        except ValueError as error:
            issues.append(str(error));result['effects']=[]
            result['effect_comparison']='CONCURRENT_CONTROL_UNPROVEN'
    for key,ref in [('off','baseline'),('health','baseline_health')]:
        if key=='off' and d.get('profile')=='b8' and d['scenario']['concurrency']>1:
            if not batch or not batch['off_exact']:issues.append('OFF_NOT_EXACT')
        elif key not in d or ref not in d or norm(d[key])!=norm(d[ref]):issues.append(key.upper()+'_NOT_EXACT')
    q=d.get('query',{}).get('result',{});ranks=q.get('ranks',[])
    if d.get('enable',{}).get('exit_code')==0:
        if {r.get('rank') for r in ranks}!={0,1} or len(ranks)!=2:issues.append('RANK_COUNTS_INCOMPLETE')
        if not q.get('counts',{}).get('complete'):issues.append('COUNTS_UNKNOWN')
        for r in ranks:
            c=r.get('counters',{})
            if type(c)is not dict:
                issues.append('COUNTERS_UNKNOWN_RANK:'+str(r.get('rank')));continue
            if set(c)!={'observed','eligible','attempted','applied','changed','consumed','restored','failed'} or any(type(v)is not int or v<0 for v in c.values()):issues.append('COUNTERS_INVALID')
            elif c['changed']>c['applied'] or c['applied']>c['attempted']:issues.append('COUNTERS_ORDER')
            if c.get('failed'):issues.append('FAILED_COUNTER_NONZERO')
        result['rank_counts']=ranks;result['completed_requests']=q.get('completed_requests')
        result['readiness_before_clean']=d.get('readiness_before_clean')
        clean=d.get('clean',{});recovery=clean.get('detach',{}).get('recovery',{})
        if clean.get('exit_code')!=0 or not all(recovery.get(k)is True for k in ('bytes_restored','resources_zero','canary_exact','restored')):issues.append('RECOVERY_PROOF_INCOMPLETE')
        archive=clean.get('detach',{}).get('evidence_archive',{})
        if archive:
            # /evidence is the service directory in the container.
            service=path.parent.parent;ap=service/Path(archive['path']).relative_to('/evidence')
            if not ap.is_file() or sha(ap)!=archive['sha256']:issues.append('EVIDENCE_ARCHIVE_SHA_MISMATCH')
            else:
                snapshots=archived_snapshots(ap)
                readers={}
                for rank,values in snapshots.items():
                    active=[v for v in values if v.get('enabled') and v.get('reader_count_basis')=='actual_qmm_calls']
                    if active:
                        v=max(active,key=lambda x:x.get('reader_observations',0));rows=v.get('readers',[])
                        readers[str(rank)]=dict(reader_observations=v.get('reader_observations'),rows=len(rows),
                            request_ids=sorted({r.get('request_id') for r in rows if r.get('request_id')}),
                            row_sizes=[r.get('paired_output',{}).get('shape',[None])[0] for r in rows])
                if readers:
                    result['persistent_reader_steps']=readers
                    expected=sum(math.ceil(r['usage']['prompt_tokens']/1024)+r['usage']['completion_tokens']-1 for r in fault)
                    result['expected_single_site_steps']=expected
                    if len(readers)!=2 or any(r['reader_observations']!=expected or r['rows']!=expected for r in readers.values()):issues.append('PERSISTENT_READER_STEP_MISMATCH')
                    result['counter_basis']='one persistent region write; actual QMM reads counted separately'
                else:
                    requests={str(rank):[v['_request_evidence'] for v in values if '_request_evidence' in v]
                              for rank,values in snapshots.items()}
                    if any(requests.values()):
                        result['actual_request_steps']={}
                        ids={}
                        for rank,values in requests.items():
                            ids[rank]=[v.get('request_id') for v in values]
                            observed=[]
                            for v in values:
                                facts=v.get('range_facts',{});steps=v.get('observed_model_steps')
                                expected=math.ceil(facts['prompt_length']/1024)+facts['max_tokens']-1 if all(type(facts.get(k))is int for k in ('prompt_length','max_tokens')) else None
                                hits=Counter(e.get('site') for e in v.get('sites',[]))
                                observed.append(dict(request_id=v.get('request_id'),model_steps=steps,expected_serial_model_steps=expected,
                                    site_hits=dict(hits),events=sum(hits.values()),coverage=v.get('coverage'),bytes_restored=v.get('bytes_restored')))
                                if steps is not None and expected is not None and steps!=expected:issues.append('MODEL_STEP_COUNT_DIFFERS:'+rank)
                                if v.get('bytes_restored') is not True:issues.append('REQUEST_BYTES_UNPROVEN:'+rank)
                            result['actual_request_steps'][rank]=observed
                        if ids.get('0')!=ids.get('1') or not ids.get('0'):issues.append('REQUEST_RANK_ASSOCIATION_MISMATCH')
                        result['step_count_review']='ACTUAL_REQUEST_AND_SITE_COUNTS_RECORDED'
                    else:result['step_count_review']='RAW_SITE_STEP_ASSOCIATION_REQUIRED'
        result['concurrency']=d.get('queue')
        if d.get('queue',{}).get('maximum_in_request_scope')==1 and d['scenario']['concurrency']>1:
            result['concurrency_note']='Concurrent host submissions were serialized by the released ingress; not simultaneous model execution.'
    result.update(review='OBSERVATION_REVIEWED' if not issues else 'ISSUES_RECORDED',issues=issues)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    rows=[review(x) for x in sorted(a.root.glob('range-*/service/range-*/result.json'))]
    a.output.write_text(json.dumps(dict(schema='dcat.night.range.review.v1',items=rows,qualification_granted=False),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'cases':len(rows),'complete':sum(r['review']!='IN_PROGRESS' for r in rows),'issues':sum(r['review']=='ISSUES_RECORDED' for r in rows)}))
