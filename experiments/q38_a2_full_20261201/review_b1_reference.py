"""Offline review of the reference host's actual requests and disk evidence."""
import hashlib,json,math,tarfile,tempfile
from pathlib import Path
from dcat_smoke import validate_audit

def need(condition,code):
    if not condition:raise ValueError(code)
def load(path):return json.loads(Path(path).read_bytes())
def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(65536),b''):digest.update(block)
    return digest.hexdigest()

def archive_check(root,reference):
    path=Path(root)/'evidence'/Path(reference['path']).relative_to('/evidence')
    need(sha(path)==reference['sha256'],'REFERENCE_ARCHIVE_SHA')
    counters={};records=0;zero_rank_guards=set()
    with tempfile.TemporaryDirectory() as tmp:
        target=Path(tmp)
        with tarfile.open(path,'r:gz') as tar:
            for member in tar:
                dest=target/member.name
                need(member.isfile() and dest.resolve().is_relative_to(target.resolve()),'REFERENCE_ARCHIVE_PATH')
                dest.parent.mkdir(parents=True,exist_ok=True)
                with tar.extractfile(member) as inp,dest.open('wb') as out:
                    for block in iter(lambda:inp.read(65536),b''):out.write(block)
        meta=load(target/'session.json');receipt=load(target/'recovery.json')
        need(not meta['active'],'REFERENCE_ARCHIVE_ACTIVE')
        need(all(receipt['recovery'].get(k)is True for k in ('restored','bytes_restored','resources_zero','canary_exact')),'REFERENCE_ARCHIVE_RECOVERY')
        for line in (target/'segments.jsonl').read_text().splitlines():
            row=json.loads(line);segment=target/row['path']
            need(segment.resolve().is_relative_to(target.resolve()) and segment.stat().st_size==row['bytes']<=meta['segment_bytes'] and sha(segment)==row['sha256'],'REFERENCE_SEGMENT_SHA')
        with (target/'records.jsonl').open() as index:
            for line in index:
                row=json.loads(line);rank=row['rank'];first,offset=row['start'];last,end=row['end'];pieces=[]
                for number in range(first,last+1):
                    segment=target/f'rank-{rank}'/f'{number//1000:06d}'/f'{number:09d}.jsonl.part'
                    raw=segment.read_bytes();pieces.append(raw[offset if number==first else 0:end if number==last else len(raw)])
                raw=b''.join(pieces);need(raw.endswith(b'\n'),'REFERENCE_RECORD_NEWLINE');raw=raw[:-1]
                need(len(raw)==row['bytes'] and hashlib.sha256(raw).hexdigest()==row['sha256'],'REFERENCE_RECORD_SHA')
                value=json.loads(raw);records+=1
                provider=value.get('response',{}).get('provider_state',{})
                if (provider.get('guard_reason')=='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK'
                    and provider.get('local_rows')==[] and provider.get('target_token_ids')==[10,11,12]):zero_rank_guards.add(rank)
                if 'evidence' in value:
                    cov=value['evidence']['coverage'];total=counters.setdefault(rank,{k:0 for k in cov})
                    for k in total:total[k]+=cov[k]
        need(records==meta['records']==reference['records'],'REFERENCE_RECORD_COUNT')
        for row in receipt['ranks']:
            need(row['state']=='KNOWN','REFERENCE_FINAL_RANK_UNKNOWN')
            if counters:need(row['counters']==counters[row['rank']],'REFERENCE_DISK_COUNTER_SUM')
            if not row['counters']['eligible'] and receipt['completed_requests']:
                need(meta['mechanism']=='external.row12_lm_head_weight' and row['rank'] in zero_rank_guards,'REFERENCE_ZERO_RANK_GUARD')
        if receipt['completed_requests']:need(sum(r['counters']['applied'] for r in receipt['ranks'])>0,'REFERENCE_NO_ACTUAL_WRITES')
        return dict(records=records,sha256=reference['sha256'],rank_counters=receipt['ranks'],active=False)

def review(root):
    root=Path(root);base=root/'evidence/normal/host';report=load(base/'reference-stress.json')
    names=['18.api_half','external.row14_int8_token_post','external.row2_faulty_requant','external.row12_lm_head_weight','external.row21_param_perturb','external.row40_in_block']
    need(report['status']=='PASSED' and [r['mechanism'] for r in report['items']]==names,'REFERENCE_STRESS_SCOPE')
    results=[]
    for item in report['items']:
        need(item['status']=='PASSED' and item['off_exact'] and item['archive_verified'],'REFERENCE_STRESS_FAILED')
        count=item['requests'];need(count>=31 if item['mechanism'] in names[:2] else count>=5,'REFERENCE_STRESS_REQUESTS')
        need(len(item['queries'])==count,'REFERENCE_QUERY_COUNT');validate_audit(item['audit']['ranks'])
        need(all(r.get('permit_present')is False for r in item['audit']['formal']),'REFERENCE_UNEXPECTED_PERMIT')
        max_bytes=0;rank_growth={}
        for i,q in enumerate(item['queries']):
            output=base/('stress-'+item['mechanism']+'-'+str(i)+'.json');need(sha(output)==q['output_sha256'],'REFERENCE_OUTPUT_SHA')
            need(q['number']==i+1 and q['bytes']<256*1024,'REFERENCE_QUERY_BOUND');max_bytes=max(max_bytes,q['bytes'])
            if q['exit_code']==5:
                need(q['error'].startswith('PERSISTENT_SNAPSHOT_LIMIT_EXCEEDED'),'REFERENCE_QUERY_ERROR');continue
            need(q['exit_code']==0,'REFERENCE_QUERY_EXIT')
            view=q['control'];need(len(view['recent_requests'])<=32,'REFERENCE_RING_BOUND')
            need(view['counts']['complete'] and len(view['ranks'])==2,'REFERENCE_RANK_COUNTERS')
            for r in view.get('persistent_snapshot',{}).get('ranks',[]):
                rank_growth.setdefault(r['rank'],[]).append((i+1,r['bytes']))
        archive=archive_check(root,item['clean']['detach']['evidence_archive'])
        growth=[]
        for rank,values in rank_growth.items():
            differences=[(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(values,values[1:])]
            need(len(differences)>=3,'REFERENCE_GROWTH_SAMPLES')
            step=max(differences);closed=item['clean']['recovery']['persistent_snapshot'];limit=closed['limit_bytes']
            close_bytes=next(r['bytes'] for r in closed['ranks'] if r['rank']==rank)
            growth.append(dict(rank=rank,samples=len(values),first=values[0],last=values[-1],max_bytes_per_request=step,
                average_bytes_per_request=(values[-1][1]-values[0][1])/(values[-1][0]-values[0][0]),snapshot_budget=limit,
                disable_reply_bytes=close_bytes,disable_query_size_ratio=close_bytes/values[-1][1],
                estimated_total_requests_at_limit=math.floor(values[-1][0]+max(0,limit-values[-1][1])/step) if step>0 else None,
                recommended_clean_by_request=math.floor(values[-1][0]+max(0,.7*limit-values[-1][1])/(1.25*step)) if step>0 else None,
                applies_only_to='this prompt, 4 generated tokens, measured configuration; not a guarantee for longer requests'))
        results.append(dict(mechanism=item['mechanism'],requests=count,max_query_bytes=max_bytes,archive=archive,growth=growth,off_exact=True,audit_zero=True))
    return dict(status='REFERENCE_HOST_A2_VERIFIED',items=results,control_limit_bytes=256*1024,
        source_manifest_sha256=sha(root/'source/source-manifest.json'),
        persistent_limitation='Persistent host replies are bounded and evidence is on disk; Worker-to-host temporary snapshots still grow; v1.1 adds query cursor pagination')
