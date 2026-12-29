"""Join actual KV operations to Engine-owned pages in this capture only."""
from .attention_fia_contract import FIA,fresh_prefill
from .attention_output_path import full_copy,region
from .contract_dataflow import capture_events
from .environment import fingerprint
from .foundation_binding import require
from .kv_reader_fragment import reader_fragment
from .kv_writer_fragment import writer_fragment
from .kv_release_contracts import review as release_review
from .kv_slot_contract import slot_map


def review_io(report,release):
    require(report['sha256']==fingerprint({k:v for k,v in report.items() if k!='sha256'})
        and report['complete'] and not report['errors'],'KV_JOIN_CAPTURE_INCOMPLETE')
    require(report['phase']==release['phase'] and report['rank']==release['rank']
        and report['boot_id']==release['boot_id'] and report['members']==release['members']
        and report['engine_id']==release['engine_id'] and report['engine_sources']==release['sources'],
        'KV_JOIN_ENGINE_IDENTITY')
    released=release_review(release);notices={}
    for page in release['pages']:
        for e in page['events']:
            if e['kind']=='before_execute':
                p=e['payload'];key=(p['request_id'],p['request_generation'],p['token_start'],p['token_count'])
                require(key not in notices,'KV_JOIN_DUPLICATE_ENGINE_STEP');notices[key]=p
    events=capture_events(report['pages']);open_calls={};writers={};calls=[];frames={}
    for end in events:
        if end['kind']=='frame_begin':frames[end['frame']]=end
        elif end['kind']=='kv_backend_begin':
            require(end['call'] not in open_calls,'KV_JOIN_DUPLICATE_CALL');open_calls[end['call']]=end
        elif end['kind']=='kv_backend_end':
            begin=open_calls.pop(end['call'],None);require(begin is not None,'KV_JOIN_MISSING_BEGIN')
            p=begin['notice'];key=(p['request_id'],p['request_generation'],p['token_start'],p['token_count'])
            require(key in notices and p==notices[key],'KV_JOIN_REAL_ENGINE_STEP')
            frame=frames[begin['frame']]
            require(frame['scheduler_notices']==[{p['request_id']:p['token_count']}],'KV_JOIN_SCHEDULER_ROWS')
            mapping=slot_map(p,begin['site'],begin['caches'][0][0]['shape'],begin['slot_values'],
                begin['block_table_values'][0],begin['sequence_lengths'][0])
            require(mapping==begin['mapping'],'KV_JOIN_SLOT_PROOF_CHANGED')
            layout=begin['block_table_layout']
            require(layout['physical_block_size']==mapping['allocation_block_size']
                and layout['logical_block_size']==layout['block_size']==mapping['kernel_block_size']
                and layout['blocks_per_phys_block']==mapping['blocks_per_allocation']
                and layout['use_hybrid_blocks']==(mapping['blocks_per_allocation']>1)
                and layout['dcp_world_size']==1 and layout['dcp_rank']==0,'KV_JOIN_BLOCK_TABLE_LAYOUT')
            pair=(begin['frame'],begin['site']);cache=[region(t[0]) for t in begin['caches']]
            if begin['boundary']=='writer':
                require(pair not in writers,'KV_JOIN_MULTIPLE_WRITERS')
                writers[pair]=dict(proof=writer_fragment(events,begin,end),mapping=mapping,cache=cache,end=end['sequence'])
            elif begin['boundary']=='reader':
                writer=writers.pop(pair,None)
                require(writer is not None and writer['mapping']==mapping and writer['cache']==cache
                    and writer['end']<begin['sequence'],'KV_JOIN_WRITER_READER_PAIR')
                if mapping['token_start']==0:
                    ops=[o for o in events[begin['sequence']+1:end['sequence']] if o['kind']=='operator' and o['schema']==FIA]
                    require(len(ops)==1,'KV_JOIN_SINGLE_PREFILL_FIA')
                    reader=dict(fresh_prefill=fresh_prefill(begin,end,ops[0],mapping['token_count']),
                        output_copy=full_copy(events,begin,end,ops[0]),actual_cache_reader=False)
                else:reader=reader_fragment(events,begin,end)
                calls.append(dict(site=begin['site'],frame=begin['frame'],step=key,mapping=mapping,
                    writer=writer['proof'],reader=reader))
            else:raise ValueError('KV_JOIN_UNKNOWN_BOUNDARY')
    require(not open_calls and not writers and calls,'KV_JOIN_INCOMPLETE')
    require({c['step'] for c in calls}==set(notices),'KV_JOIN_ENGINE_STEP_COVERAGE')
    sites=set(report['roles']['attention.full_attention_backend'])
    for frame in frames:
        seen=[c['site'] for c in calls if c['frame']==frame]
        require(len(seen)==len(sites) and set(seen)==sites,'KV_JOIN_LAYER_COVERAGE')
    require(all(any(c['site']==s and c['reader'].get('actual_cache_reader') is True for c in calls) for s in sites),
        'KV_JOIN_CACHE_READER_REQUIRED')
    proof=dict(calls=calls,engine_proof_sha256=released['sha256'],head_ownership_proven=False,
        mutation_recovery_proven=False,binding_granted=False)
    return dict(proof,sha256=fingerprint(proof))
