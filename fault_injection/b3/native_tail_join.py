from .kv_backend_join import review_io
from .kv_backend_binding import BACKEND_SHA,TABLE_SHA
from .kv_head_contract import local_heads
from .kv_route_contract import reader_routes
from .entry_contract_catalog import REGISTRY
from .contract_dataflow import capture_events
from .foundation_binding import require
from .environment import fingerprint
from .native_tail_fragment import review_lease

def backend_review(report,release):
    proof=review_io(report,release);sites=set(report['roles']['attention.full_attention_backend'])
    require(sites==set(report['head_sources'])==set(report['route_sources']),'KV_BIND_SITE_FACTS')
    for site in sites:
        for name in ('reshape_and_cache','forward_impl'):
            rows=[r for r in report['sources'][site] if r.get('name')==name]
            require(rows and all(row['source_sha256']==BACKEND_SHA for row in rows)
                and len({row['source_path'] for row in rows})==1,'KV_BIND_BACKEND_SOURCE_UNREVIEWED')
        reader_routes(report['route_sources'][site])
    require(report['block_table_sources'] and all(row['functions'] and all(
        fn['source_sha256']==TABLE_SHA for fn in row['functions']) for row in report['block_table_sources']),
        'KV_BIND_BLOCK_TABLE_SOURCE_UNREVIEWED')
    heads={}
    for site in sites:
        shapes={tuple(c['mapping']['cache_shape']) for c in proof['calls'] if c['site']==site}
        require(len(shapes)==1,'KV_BIND_CACHE_LAYOUT_CHANGED')
        shape=list(next(iter(shapes)));head=report['head_sources'][site]
        local_heads(report['rank'],tuple(report['members']),head,shape)
        heads[site]=dict(rank=report['rank'],head=head,cache_shape=shape)
    if report['phase']=='fault':
        require(report['recipe_name'] in REGISTRY['recipes'] and 'C31' in REGISTRY['recipes'][report['recipe_name']]['required_contract_ids']
            and set(report['active_sites'])==sites and set(report['counts'])==sites
            and all(c[0]==c[1]>0 and c[2]==0 for c in report['counts'].values()),'KV_BIND_FAULT_CONSUMPTION')
    return dict(io=proof,heads=heads,sha256=fingerprint(dict(io=proof,heads=heads)),binding_granted=False)


def review(report,release):
    result=backend_review(report,release);events=capture_events(report['pages'])
    fault=report['phase']=='fault';proofs=[];probed=set()
    for call in result['io']['calls']:
        if not call['reader'].get('actual_cache_reader'):continue
        rows=[e for e in events if e['kind']==('native41_fault' if fault else 'native41_private')
            and e['reader_call']==call['reader']['call'] and e['site']==call['site'] and e['frame']==call['frame']]
        if not fault and not rows:continue
        require(len(rows)==1,'NATIVE41_READER_PROOF');row=rows[0];ref=row['reference'];m=call['mapping']
        require(m['token_count']==1 and m['token_start']>0 and m['slots']==[ref['slot']]
            and ref['heads']==m['local_heads'] and ref['head_size']==m['head_width'],'NATIVE41_SLOT_HEAD_JOIN')
        require(ref['original_sha256']==call['writer']['written_sha256'][1],'NATIVE41_FRESH_WRITER_BYTES')
        if fault:
            inner=events[row['reader_sequence']];outer=events[call['reader']['operator_sequence']]
            require(inner['kind']=='native41_reader' and inner['reader_call']==call['reader']['call']
                and inner['schema']==outer['schema'] and inner['outputs']==outer['outputs']
                and all(inner['inputs'][n]==outer['inputs'].get(n,[]) for n in ('query','key','value','block_table'))
                and inner['written_sha256']==ref['expected_sha256'],'NATIVE41_REAL_FIA')
            leases=[events[i] for i in row['lease_sequences']]
            require(all(e['frame']==row['frame'] for e in leases),'NATIVE41_LEASE_FRAME')
            proof=review_lease(leases,ref,row['target'][0],row['reader_sequence'])
            require(row['restored_sha256']==ref['original_sha256'],'NATIVE41_RESTORE')
        else:
            proof=row['private_probe']
            require(proof['status']=='PRIVATE_NATIVE_ROUNDTRIP_PASSED' and proof['native_regions']==0
                and proof['original_bytes_unchanged'] and proof['original_sha256']==proof['restored_sha256']==ref['original_sha256'],
                'NATIVE41_PRIVATE_ABI')
            probed.add(call['site'])
        proofs.append(dict(site=call['site'],frame=call['frame'],proof=proof))
    sites=set(report['roles']['attention.full_attention_backend'])
    require(proofs and {p['site'] for p in proofs}==sites,'NATIVE41_ALL_SITES')
    if not fault:require(probed==sites,'NATIVE41_PRIVATE_ALL_SITES')
    else:require(len(proofs)==sum(c['reader'].get('actual_cache_reader') is True for c in result['io']['calls']),
        'NATIVE41_EVERY_DECODE')
    result['native_proofs']=proofs
    result['sha256']=fingerprint({k:v for k,v in result.items() if k!='sha256'})
    return result
