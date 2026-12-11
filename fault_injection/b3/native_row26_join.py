"""Review complete source/reader/lease chains, not counters alone."""
from .contract_dataflow import capture_events
from .environment import fingerprint
from .foundation_binding import require


def lease_chain(events,target,byte_count):
    leases={};copies=[];consumed=[];restored=[]
    for e in events:
        require(e['proof_sha256']==fingerprint({k:v for k,v in e.items() if k not in ('kind','proof_sha256','sequence')}),
            'NATIVE26_LEASE_PROOF_SHA')
        method=e['method'];token=e['token']
        if method=='acquire':
            require(token not in leases and e['before']==e['after']['sha256'] and not e['after']['applied'],
                'NATIVE26_ACQUIRE_ORDER')
            leases[token]=dict(before=e['before'],tensor=e['tensor'],written=False,consumed=False)
        elif method=='copy':
            require(token in leases and e['source'] in leases and not leases[token]['written'],'NATIVE26_COPY_ORDER')
            require(e['after']['sha256']==e['source_before']['sha256'] and e['after']['applied'],
                'NATIVE26_COPY_REFERENCE')
            leases[token].update(written=True,write=e['after']['sha256']);copies.append(leases[token]['tensor'][0])
        elif method=='consumed':
            require(token in leases and leases[token]['written'] and not leases[token]['consumed'],
                'NATIVE26_CONSUMER_ORDER')
            require(e['before']['sha256']==e['after']['sha256']==leases[token]['write'] and e['after']['consumed'],
                'NATIVE26_CONSUMER_BYTES')
            leases[token]['consumed']=True;consumed.append(token)
        elif method=='restore':
            require(token in leases and (not leases[token]['written'] or leases[token]['consumed']),
                'NATIVE26_RESTORE_ORDER')
            require(e['after']['sha256']==leases[token]['before'],'NATIVE26_RESTORE_BYTES')
            restored.append(token);del leases[token]
        else:raise ValueError('NATIVE26_UNEXPECTED_NATIVE_OPERATION')
    require(not leases and len(copies)==len(consumed)==(byte_count+(1<<20)-1)//(1<<20)
        and len(restored)==len(copies)*2,'NATIVE26_WHOLE_REGION_LEASE_COVERAGE')
    offset=target['offset']
    for t in copies:
        require(t['storage_id']==target['storage_id'] and t['dtype']==target['dtype']=='torch.bfloat16'
            and len(t['shape'])==1 and t['stride']==[1] and t['offset']==offset,'NATIVE26_CONTIGUOUS_CHUNK_COVERAGE')
        offset+=t['shape'][0]
    require((offset-target['offset'])*2==byte_count,'NATIVE26_REGION_BYTES')
    return dict(chunks=len(copies),bytes=byte_count,leases=len(restored))


def review(report):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'}),'NATIVE26_REPORT_SHA')
    require(report['complete'] and not report['errors'],'NATIVE26_INCOMPLETE')
    events=capture_events(report['pages']);fault=report['phase']=='fault'
    frames={e['frame']:e for e in events if e['kind']=='frame_begin'};groups={};proofs=[];probes=set()
    for e in events:
        if e['kind'].startswith('native26_'):groups.setdefault((e['frame'],e['site']),{}).setdefault(e['kind'],[]).append(e)
    sites=set(report['roles']['attention.full_attention_backend'])
    from .row26_geometry import dimensions
    from .row26 import maximum_rows
    geometries=report.get('geometries')
    if report.get('schema')=='dcat.native-row26-contract.v2':
        require(isinstance(geometries,dict) and set(geometries)==sites,'NATIVE26_BOUND_GEOMETRIES_REQUIRED')
        for geometry in geometries.values():dimensions(**geometry)
    else:
        require(report.get('schema') in (None,'dcat.native-row26-contract.v1') and geometries is None,'NATIVE26_GEOMETRY_SCHEMA_REQUIRED')
        geometries={site:dict(source_columns=3072,residual_columns=5120) for site in sites}
    for (frame,site),g in groups.items():
        expected={'native26_fia','native26_norm_before','native26_norm_reader','native26_norm_after'}|({'native26_fault'} if fault else set())
        require(site in sites and set(g)==expected and all(len(v)==1 for v in g.values()),'NATIVE26_FRAME_CHAIN')
        g={k:v[0] for k,v in g.items()};f=g['native26_fia'];b=g['native26_norm_before'];a=g['native26_norm_after'];reader=g['native26_norm_reader']
        notices=frames[frame]['scheduler_notices']
        # InputBatch is populated inside execute_model. Join the actual
        # attention computation, not its stale entry snapshot.
        boundaries=[e for e in events if e['kind']=='attention_begin' and e['call']==f['boundary']]
        require(len(boundaries)==1 and boundaries[0]['frame']==frame and boundaries[0]['site']==site
            and boundaries[0]['boundary']=='compute' and boundaries[0]['sequence']<f['sequence']
            and boundaries[0]['metadata']['num_actual_tokens']==f['rows'],'NATIVE26_ACTUAL_COMPUTE_BOUNDARY')
        requests=boundaries[0]['rows']
        require(len(notices)==1 and len(notices[0])==1 and requests['status']=='OBSERVED'
            and set(requests['request_ids'])==set(notices[0])==set(f['requests'])
            and requests['request_to_row']=={rid:i for i,rid in enumerate(requests['request_ids'])}
            and f['rows']==sum(notices[0].values())==b['proof']['rows'],'NATIVE26_ACTUAL_TOKEN_ROWS')
        require(f['sequence']<b['sequence']<reader['sequence']<a['sequence']
            and all(e['source_sequence']==f['sequence'] for e in (b,reader,a)),'NATIVE26_SAME_STEP_SOURCE_JOIN')
        require(f['sha256']==b['proof']['source_sha256'] and a['restored_sha256']==b['proof']['residual_sha256'],
            'NATIVE26_SOURCE_AND_RECOVERY')
        geometry=geometries[site]
        require(len(f['tensor'])==1 and len(b['target'])==1,'NATIVE26_TENSOR_RECORDS')
        require(f['tensor'][0]['shape']==[f['rows'],geometry['source_columns']]
            and b['target'][0]['shape']==[f['rows'],geometry['residual_columns']]
            and f['tensor'][0]['dtype']==b['target'][0]['dtype']=='torch.bfloat16','NATIVE26_TENSOR_GEOMETRY')
        require(all(b['proof'][k]==v for k,v in geometry.items())
            and 0<f['rows']<=b['proof']['max_rows']==maximum_rows(geometry['residual_columns']),'NATIVE26_PREFIX_LAYOUT')
        if fault:
            e=g['native26_fault'];require(e['reference']==dict(b['proof'],replacement_sha256=e['reference']['replacement_sha256'])
                and e['reader']==reader['reader'] and e['source_sequence']==f['sequence'],'NATIVE26_ACTUAL_FAULT_REFERENCE')
            seq=e['lease_sequences'];native=[events[n] for n in seq]
            require(seq==sorted(set(seq)) and b['sequence']<min(seq)<reader['sequence']<max(seq)<e['sequence']<a['sequence'],
                'NATIVE26_ACTUAL_NATIVE_ORDER')
            require(all(n['sequence']<reader['sequence'] for n in native if n['method'] in ('acquire','copy'))
                and all(reader['sequence']<n['sequence'] for n in native if n['method'] in ('consumed','restore')),
                'NATIVE26_REAL_READER_BEFORE_RESTORE')
            require(all(n['kind']=='native_lease' and n['frame']==frame and n['requests']==f['requests'] for n in native),
                'NATIVE26_LEASE_FRAME_JOIN')
            native_proof=lease_chain(native,b['target'][0],f['rows']*geometry['residual_columns']*2)
        else:
            native_proof=None
            if 'private_probe' in b:
                p=b['private_probe'];require(p['status']=='PRIVATE_NATIVE_ROUNDTRIP_PASSED'
                    and p['original_sha256']==p['restored_sha256']==b['proof']['residual_sha256']
                    and p['native_regions']==0 and p['original_bytes_unchanged'] is True,'NATIVE26_PRIVATE_ABI_RECOVERY')
                probes.add(site)
        proofs.append(dict(frame=frame,site=site,requests=f['requests'],rows=f['rows'],native=native_proof))
    require(proofs and {p['site'] for p in proofs}==sites,'NATIVE26_ALL_TARGETS_REQUIRED')
    if not fault:require(probes==sites,'NATIVE26_PRIVATE_ABI_ALL_TARGETS')
    return dict(proofs=proofs,sha256=fingerprint(proofs),frames_sha256=fingerprint([
        {k:v for k,v in p.items() if k!='native'} for p in proofs]),qualification_granted=False)
