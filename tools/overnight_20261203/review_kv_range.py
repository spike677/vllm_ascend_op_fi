"""Offline KV call/region/reader audit; never imported by the NPU runner."""
import argparse,hashlib,json,math,re
from collections import Counter,defaultdict
from pathlib import Path
from review_range import archived_snapshots

COUNTS=('observed','eligible','attempted','applied','changed','consumed','restored','failed')
SHA=re.compile('[0-9a-f]{64}')


def review(snapshots,censuses,*,prompt_tokens,completion_tokens,requests):
    issues=[];result={};joins={}
    if set(snapshots)!={0,1} or sorted(x.get('rank') for x in censuses)!=[0,1]:
        raise ValueError('KV_TWO_RANKS_REQUIRED')
    expected_steps=math.ceil(prompt_tokens/1024)+completion_tokens-1
    expected_tokens=prompt_tokens+completion_tokens-1
    for rank in (0,1):
        candidates=[v for v in snapshots[rank] if v.get('enabled') and 'region_events' in v]
        if not candidates:raise ValueError('KV_ENABLED_CALL_SNAPSHOT_MISSING:'+str(rank))
        v=max(candidates,key=lambda x:len(x.get('events',[])))
        identities={(x.get('owner'),x.get('generation')) for x in candidates}
        if len(identities)!=1 or not isinstance(v.get('owner'),str) or not v['owner'] or type(v.get('generation'))is not int or v['generation']<1:
            issues.append('PER_RANK_PROVIDER_IDENTITY_CHANGED:'+str(rank))
        sites=next(x['full_attention_modules'] for x in censuses if x['rank']==rank)
        if len(set(sites))!=len(sites) or sorted(v['selected_sites'])!=sorted(sites):
            issues.append('CENSUS_SITE_MISMATCH:'+str(rank))
        events=v['events'];regions=v['region_events'];readers=v['readers']
        if [x.get('sequence') for x in events]!=list(range(1,len(events)+1)):
            issues.append('CALL_SEQUENCE_GAP_OR_DUPLICATE:'+str(rank))
        region_map={x.get('name'):x for x in regions}
        if len(region_map)!=len(regions):issues.append('REGION_DUPLICATE:'+str(rank))
        reader_map={x.get('region'):x for x in readers}
        if len(reader_map)!=len(readers):issues.append('FIRST_READER_DUPLICATE:'+str(rank))
        grouped=defaultdict(lambda:defaultdict(list));covered=set()
        for event in events:
            rid=event.get('request_id');site=event.get('site');slots=event.get('slot_mapping')
            if not rid or site not in sites or type(slots)is not list or not slots:
                issues.append('CALL_IDENTITY_OR_SLOTS_MISSING:'+str(rank));continue
            grouped[rid][site].append(len(slots))
            if any(type(event.get(k))is not int or event[k]<0 for k in COUNTS):
                issues.append('CALL_COUNTER_INVALID:'+str(rank));continue
            if event['changed']>event['applied'] or event['applied']>event['attempted'] or event['failed']:
                issues.append('CALL_COUNTER_ORDER_OR_FAILURE:'+str(rank))
            if not event['applied']:continue
            if event['consumed']!=1 or event['restored']!=1 or not event.get('regions'):
                issues.append('APPLIED_CALL_NOT_CONSUMED_OR_RESTORED:'+str(rank))
            for name in event.get('regions',[]):
                covered.add(name);region=region_map.get(name,{});reader=reader_map.get(name,{})
                before=region.get('before_sha256');after=region.get('restored_sha256')
                if not isinstance(before,str) or not SHA.fullmatch(before) or before!=after or region.get('restored')!=1:
                    issues.append('REGION_BYTE_RESTORE_UNPROVEN:'+str(rank))
                if region.get('consumed')!=1 or reader.get('device_read_completed')is not True or reader.get('request_id')!=rid:
                    issues.append('REGION_REAL_READER_UNPROVEN:'+str(rank))
        if len(grouped)!=requests:issues.append('REQUEST_COUNT_MISMATCH:'+str(rank))
        for rid,by_site in grouped.items():
            if set(by_site)!=set(sites):issues.append('REQUEST_SITE_COVERAGE_MISMATCH:'+str(rank))
            for sizes in by_site.values():
                if len(sizes)!=expected_steps or sum(sizes)!=expected_tokens:
                    issues.append('WRITER_STEP_OR_TOKEN_COUNT_MISMATCH:'+str(rank))
        if covered!=set(region_map):issues.append('REGION_CALL_JOIN_INCOMPLETE:'+str(rank))
        totals={k:sum(e[k] for e in events) for k in COUNTS} if all(type(e.get(k))is int and e[k]>=0 for e in events for k in COUNTS) else None
        if totals!=v.get('coverage'):issues.append('COVERAGE_SUM_MISMATCH:'+str(rank))
        reads=[x.get('readers') for x in regions]
        if any(type(n)is not int or n<0 for n in reads) or sum(n for n in reads if type(n)is int)!=v.get('reader_observations'):
            issues.append('REGION_READER_SUM_MISMATCH:'+str(rank))
        joins[str(rank)]=[(e.get('request_id'),e.get('sequence'),e.get('site'),len(e['slot_mapping']) if type(e.get('slot_mapping'))is list else None,
                          e.get('eligible'),e.get('applied'),e.get('consumed'),e.get('restored')) for e in events]
        result[str(rank)]=dict(calls=len(events),regions=len(regions),first_reader_proofs=len(readers),
            reader_observations=v.get('reader_observations'),coverage=totals,
            requests={rid:{site:sizes for site,sizes in values.items()} for rid,values in grouped.items()},
            owner=v.get('owner'),generation=v.get('generation'))
    if joins['0']!=joins['1']:issues.append('CROSS_RANK_REQUEST_CALL_JOIN_MISMATCH')
    return dict(schema='dcat.night.kv.range-review.v1',ranks=result,expected_steps_per_site=expected_steps,
        expected_tokens_per_site=expected_tokens,issues=sorted(set(issues)),
        review='ISSUES_RECORDED' if issues else 'KV_CALL_REGION_READER_PROOFS_REVIEWED',
        qualification_granted=False,
        provider_identity_scope='Owner/generation pinned independently within each rank, as required by persistent_product_host; not equated across ranks.',
        note='Request IDs are joined across ranks and actual call/region readers. HTTP response association requires separate evidence; token settings here must be equal across the observed requests.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--census',type=Path,required=True);p.add_argument('--prompt-tokens',type=int,required=True)
    p.add_argument('--completion-tokens',type=int,required=True);p.add_argument('--requests',type=int,required=True)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if hashlib.sha256(a.archive.read_bytes()).hexdigest()!=a.sha256:raise ValueError('KV_ARCHIVE_SHA_MISMATCH')
    d=review(archived_snapshots(a.archive),json.loads(a.census.read_bytes()),prompt_tokens=a.prompt_tokens,
             completion_tokens=a.completion_tokens,requests=a.requests)
    d.update(archive_sha256=a.sha256,census_sha256=hashlib.sha256(a.census.read_bytes()).hexdigest(),
             reviewer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             archive_reader_sha256=hashlib.sha256(Path(__file__).with_name('review_range.py').read_bytes()).hexdigest())
    a.output.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(review=d['review'],issues=d['issues'],calls={k:v['calls'] for k,v in d['ranks'].items()})))
