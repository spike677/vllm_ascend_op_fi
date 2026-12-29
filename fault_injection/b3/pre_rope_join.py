"""C15 reference to actual C16 writer and C18 reader in one Engine step."""
from .contract_dataflow import capture_events
from .foundation_binding import require
from .environment import fingerprint
from .rope_contract_observer import FUSED
from .pre_rope_sources import PINNED
from .pre_rope_fragment import same_region


def review(report,io):
    events=capture_events(report['pages']);sites=set(report['roles']['attention.full_attention_backend'])
    sources=report.get('pre_rope_sources',[])
    require(sources and all(any(row.get('source_sha256')==digest for row in sources) for digest in PINNED.values()),
        'PRE_ROPE_REVIEWED_SOURCES_REQUIRED')
    phase=report['phase'];require(phase in ('baseline','fault'),'PRE_ROPE_PHASE')
    if phase=='fault':
        from .recipes import RECIPES
        recipe=RECIPES.get(report['recipe_name'],{})
        require(recipe.get('scale_source')=='pre','PRE_ROPE_FAULT_RECIPE')
    calls={(c['frame'],c['site']):c for c in io['calls']};found=set();proofs=[]
    references={e['sequence']:e for e in events if e['kind']=='pre_rope_reference'}
    for event in events:
        if event['kind']!='pre_rope_writer':continue
        key=event['frame'],event['site'];require(key in calls and key not in found,'PRE_ROPE_WRITER_COVERAGE')
        call=calls[key];ref=references.pop(event['reference_sequence'],None)
        require(ref is not None and (ref['frame'],ref['site'])==key and ref['sequence']<event['sequence'],
            'PRE_ROPE_REFERENCE_FRAME_JOIN')
        p=ref['proof'];w=event['proof']
        require(p['sha256']==fingerprint({k:v for k,v in p.items() if k!='sha256'})
            and w['reference_sha256']==p['sha256'] and p['schema']==FUSED
            and p['private_reference_only'] is True,'PRE_ROPE_REFERENCE_PROOF')
        lookup=ref['lookup'];require(lookup['verified'] and lookup['handler'] is None
            and all(p['options'][k]==v for k,v in lookup['expected_options'].items()),'PRE_ROPE_ACTUAL_LOOKUP')
        begins=[e for e in events if e['kind']=='kv_backend_begin' and e['boundary']=='writer'
            and e['call']==event['writer_call']]
        require(len(begins)==1,'PRE_ROPE_SINGLE_REAL_WRITER');begin=begins[0]
        require((begin['frame'],begin['site'])==key and event['sequence']<begin['sequence']
            and begin['call']==call['writer']['call'] and w['actual_key']['sha256']==begin['expected_writer_sha256'][0],
            'PRE_ROPE_ACTUAL_WRITER_INPUT')
        require(w['baseline']==(phase=='baseline'),'PRE_ROPE_BASELINE_FAULT_MIXED')
        if phase=='baseline':require(same_region(p['actual_key'],w['actual_key']),'PRE_ROPE_BASELINE_CHANGED')
        else:
            q=event.get('quantization')
            require(q is not None and q['reference_sha256']==p['sha256']
                and same_region(p['actual_key'],q['key']) and same_region(p['reference_key'],q['reference'])
                and q['granularity']==recipe['granularity'] and q['format']==recipe['format']
                and all(q['output'][k]==w['actual_key'][k] for k in ('shape','dtype','device','sha256')),
                'PRE_ROPE_QUANTIZER_CONSUMPTION')
        found.add(key);proofs.append(dict(site=event['site'],frame=event['frame'],step=call['step'],
            reference=p['sha256'],writer=call['writer'],actual_cache_reader=call['reader'].get('actual_cache_reader') is True))
    require(not references and found==set(calls) and {x['site'] for x in proofs}==sites,
        'PRE_ROPE_COMPLETE_CALL_COVERAGE')
    require(all(any(x['site']==site and x['actual_cache_reader'] for x in proofs) for site in sites),
        'PRE_ROPE_REAL_CACHE_CONSUMER_REQUIRED')
    return dict(phase=phase,proofs=proofs,sha256=fingerprint(proofs),binding_granted=False,qualification_granted=False)
