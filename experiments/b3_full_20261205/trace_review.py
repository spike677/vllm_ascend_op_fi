"""Verify paginated Worker evidence; never create or grant qualification.

The caller must separately verify installed source/deployment/model identity,
site coverage, control receipts, effects, recovery requests, and group audit.
"""
import hashlib
import json

COUNTERS=('observed','eligible','attempted','applied','changed','consumed','restored','failed')


def require(condition,code):
    if not condition:raise ValueError('B3_TRACE_REVIEW_'+code)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


def same_tensor(left,right):
    if not isinstance(left,dict) or not isinstance(right,dict):return False
    for value in (left,right):
        sha=value.get('logical_sha256')
        if not isinstance(sha,str) or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):return False
        if not isinstance(value.get('shape'),list) or not isinstance(value.get('dtype'),str):return False
    return all(left.get(k)==right.get(k) for k in ('shape','dtype','logical_sha256','logical_bytes'))


def review_pages(pages,*,expected_identity,allow_legal_writer=False):
    require(bool(pages),'PAGES_REQUIRED')
    cursor=0;events=[];summary=pages[0]['summary']
    require(summary.get('identity')==expected_identity,'IDENTITY')
    require(expected_identity.get('mode')=='acceptance','MODE')
    for i,page in enumerate(pages):
        require(page.get('identity')==expected_identity and page.get('summary')==summary,'PAGE_IDENTITY_CHANGED')
        require(type(page.get('cursor')) is int and page['cursor']==cursor,'CURSOR_GAP')
        rows=page.get('events');require(isinstance(rows,list) and len(rows)<=128,'PAGE_SIZE')
        require([row.get('sequence') for row in rows]==list(range(cursor,cursor+len(rows))),'SEQUENCE')
        events.extend(rows);cursor+=len(rows)
        require(page.get('next_cursor')==(cursor if i+1<len(pages) else None),'NEXT_CURSOR')
    require(cursor==summary.get('event_count') and cursor>0,'EVENT_COUNT')
    doc={k:v for k,v in summary.items() if k not in ('sha256','event_count')};doc['events']=events
    require(digest(doc)==summary.get('sha256'),'DOCUMENT_SHA')
    require(doc.get('schema')=='dcat.b3.acceptance.trace.v1' and
            doc.get('complete') is True and doc.get('capacity_exhausted') is False,'INCOMPLETE')
    require(doc.get('qualification_granted') is False,'UNEXPECTED_QUALIFICATION_CLAIM')
    totals={k:0 for k in COUNTERS};sites=set();skipped=[]
    for row in events:
        c=row.get('counts');require(isinstance(c,dict) and set(c)==set(COUNTERS),'COUNT_FIELDS')
        require(all(type(c[k]) is int and c[k]>=0 for k in COUNTERS),'COUNT_TYPE')
        require(c['observed']==1 and c['eligible'] in (0,1) and c['changed'] in (0,1),'COUNT_RANGE')
        require(isinstance(row.get('site'),str) and bool(row['site']),'SITE')
        ids=row.get('request_ids');require(isinstance(ids,list) and bool(ids) and
            all(isinstance(r,str) and r for r in ids) and len(set(ids))==len(ids),'REQUEST_JOIN')
        sites.add(row['site'])
        for k in COUNTERS:totals[k]+=c[k]
        if not c['eligible']:
            require(all(c[k]==0 for k in COUNTERS if k not in ('observed','eligible')) and bool(row.get('reason')),'SKIP')
            skipped.append(dict(site=row['site'],reason=row['reason']));continue
        require(all(c[k]==1 for k in ('attempted','applied','consumed','restored')) and c['failed']==0,'TRANSITIONS')
        require(not row.get('first_failure'),'FIRST_FAILURE')
        require(type(row.get('reader_calls')) is int and row['reader_calls']>=1 and
            isinstance(row.get('readers'),list) and bool(row['readers']) and all(isinstance(r,str) and r for r in row['readers']),'REAL_READER')
        require(same_tensor(row.get('replacement'),row.get('reference')),'REFERENCE')
        require(c['changed']==int(not same_tensor(row.get('original'),row.get('replacement'))),'CHANGED_COUNT')
        if 'actual_write' in row:require(same_tensor(row['actual_write'],row['reference']),'ACTUAL_WRITE')
        if 'native_quantized_before_real_hccl' in row:
            require(same_tensor(row['native_quantized_before_real_hccl'],row['reference']),'NATIVE_SEND_BUFFER')
        recovery=row.get('recovery',{});require(bool(recovery.get('boundary')),'RECOVERY_BOUNDARY')
        if recovery['boundary']=='ACTUAL_LEGAL_WRITER_REPLACES_OLD_LEASE':
            require(allow_legal_writer and recovery.get('old_snapshot_written_back') is False and
                recovery.get('request_generation')==row.get('request_generation') and
                same_tensor(recovery.get('actual'),recovery.get('expected')),'LEGAL_WRITER_RECOVERY')
        else:require(same_tensor(recovery,row.get('original')),'BYTE_RECOVERY')
        if doc.get('count_basis')=='owned_primary_scale_with_auxiliary_mirror':
            require(row.get('parameter_role')=='weight_scale','PRIMARY_SCALE_ROLE')
            auxiliaries=row.get('auxiliary_regions')
            require(isinstance(auxiliaries,list) and len(auxiliaries)==1,'SCALE_MIRROR_REQUIRED')
            aux=auxiliaries[0]
            require(row['original']['dtype']=='torch.bfloat16' and
                aux.get('original',{}).get('dtype')=='torch.float32' and
                aux.get('original',{}).get('shape')==row['original']['shape'],'SCALE_MIRROR_LAYOUT')
            require(aux.get('role')=='weight_scale_fp32' and aux.get('consumer_required') is False and
                aux.get('consumed') is False and aux.get('reason')=='PINNED_NONCHUNKED_W8A8_READS_PRIMARY_SCALE',
                'SCALE_MIRROR_ROLE')
            require(aux.get('applied') is True and aux.get('restored') is True,'SCALE_MIRROR_TRANSITIONS')
            require(same_tensor(aux.get('replacement'),aux.get('reference')) and
                same_tensor(aux.get('actual_write'),aux.get('reference')),'SCALE_MIRROR_WRITE')
            require(aux.get('recovery',{}).get('boundary')=='STANDARD_SNAPSHOT_RESTORE_AFTER_DRAIN' and
                same_tensor(aux.get('recovery'),aux.get('original')),'SCALE_MIRROR_RECOVERY')
        else:require('auxiliary_regions' not in row,'UNEXPECTED_AUXILIARY_REGIONS')
        if 'alias_chain' in row:
            chain=row['alias_chain']
            require(chain.get('natural_base_view') is True and chain.get('writer_calls')==1 and
                chain.get('private_writer_storage') is True and chain.get('base_writeback') is False and
                same_tensor(chain.get('base_before'),chain.get('base_after')) and
                same_tensor(chain.get('base_after'),row['replacement']) and
                same_tensor(chain.get('completed_writer'),row['original']),'ALIAS_CHAIN')
    require(totals==summary['counts'],'COUNT_SUM')
    return dict(status='TRACE_VERIFIED',identity=expected_identity,counts=totals,sites=sorted(sites),
        skips=skipped,sha256=summary['sha256'],qualification_granted=False,
        remaining_checks=['installed_identity','site_coverage','group_ownership','controls','effects','recovery_requests','audit'])


def review_group(pages_by_rank,*,expected_identities,allow_legal_writer=False):
    require(set(pages_by_rank)==set(expected_identities),'GROUP_RANKS')
    require(bool(expected_identities),'GROUP_EMPTY')
    common=None;results={}
    for rank,identity in expected_identities.items():
        require(type(rank) is int and identity.get('rank')==rank,'RANK_IDENTITY')
        key=tuple(identity.get(k) for k in ('mode','owner','generation','recipe_sha256'))
        if common is None:common=key
        require(common==key,'GROUP_DIVERGED')
        results[rank]=review_pages(pages_by_rank[rank],expected_identity=identity,allow_legal_writer=allow_legal_writer)
    require(sum(r['counts']['eligible'] for r in results.values())>0 and
            sum(r['counts']['changed'] for r in results.values())>0,'GROUP_NO_CHANGE')
    return dict(status='GROUP_TRACES_VERIFIED',ranks=results,qualification_granted=False)
