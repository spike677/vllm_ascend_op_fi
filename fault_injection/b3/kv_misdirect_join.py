"""C21 actual owned-slot evidence joined to reviewed C16/C18/C20 calls."""
from .contract_dataflow import capture_events
from .environment import fingerprint
from .foundation_binding import require
from .kv_misdirect_fragment import destination,postwrite
from .kv_misdirect_sources import PINNED,FUNCTIONS


def review(report,io):
    events=capture_events(report['pages']);sites=set(report['roles']['attention.full_attention_backend'])
    sources=report.get('misdirect_sources',[])
    require(sources and {x['module'].rsplit('.',1)[-1] for x in sources}==set(PINNED)
        and all(x['source_sha256']==PINNED[x['module'].rsplit('.',1)[-1]] for x in sources),
        'KV_MISDIRECT_REVIEWED_SOURCES_REQUIRED')
    expected={('fault_injection.b3.'+module,name) for module,names in FUNCTIONS.items() for name in names}
    require(len(sources)==len(expected) and {(x['module'],x['name']) for x in sources}==expected,
        'KV_MISDIRECT_SOURCE_FUNCTION_COVERAGE')
    calls={(c['frame'],c['site']):c for c in io['calls']};proofs=[]
    if report['phase']=='baseline':
        seen={s:set() for s in sites}
        for event in events:
            if event['kind']!='kv_backend_end' or event['boundary']!='writer':continue
            call=calls[(event['frame'],event['site'])];rows=event.get('misdirect_baseline')
            require(type(rows) is dict and set(rows)=={'in_block','cross_block'},'KV_MISDIRECT_BASELINE_REQUIRED')
            for relation,row in rows.items():
                p=row['destination_proof'];checked=destination(call['mapping'],[],relation,p['source'],p['destination'])
                require(checked==p and row['mutation_performed'] is False,'KV_MISDIRECT_BASELINE_CHANGED')
                if not p['skipped']:
                    # Private hypothetical result only. Actual wrong writes,
                    # consumption and recovery remain a later fault test.
                    private=postwrite(p,row['old_source'],row['intended_source'],row['correct_destination'],
                        row['old_source'],row['intended_source'],row['intended_source'],row['correct_destination'])
                    seen[event['site']].add(relation)
                    proofs.append(dict(site=event['site'],frame=event['frame'],relation=relation,private=private))
        require(all(v=={'in_block','cross_block'} for v in seen.values()),'KV_MISDIRECT_BOTH_RELATIONS_UNOBSERVED')
    else:
        require(report['phase']=='fault','KV_MISDIRECT_REVIEW_PHASE')
        from .recipes import RECIPES
        recipe=RECIPES.get(report.get('recipe_name'),{})
        require(recipe.get('handler')=='misdirect','KV_MISDIRECT_FAULT_RECIPE')
        found=set();consumed=set()
        for event in events:
            if event['kind']!='kv_misdirect_result':continue
            key=(event['frame'],event['site']);require(key in calls and key not in found,'KV_MISDIRECT_EVENT_COVERAGE')
            found.add(key);call=calls[key];p=event['destination_proof']
            require(p['relation']==recipe['block_relation'],'KV_MISDIRECT_RECIPE_RELATION')
            checked=destination(call['mapping'],p['held'],p['relation'],p['source'],p['destination'])
            require(checked==p,'KV_MISDIRECT_DESTINATION_CHANGED')
            begin=events[event['writer_begin']];end=events[event['writer_end']]
            require(begin['kind']=='kv_backend_begin' and end['kind']=='kv_backend_end'
                and begin['call']==end['call']==call['writer']['call'] and begin['notice']==event['notice']
                and end['sequence']<event['sequence'],'KV_MISDIRECT_POSTWRITE_ORDER')
            readers=[e for e in events if e['kind']=='kv_backend_begin' and e['boundary']=='reader'
                and e['frame']==event['frame'] and e['site']==event['site']]
            require(len(readers)==1 and event['sequence']<readers[0]['sequence'],'KV_MISDIRECT_BEFORE_REAL_READER')
            if p['skipped']:require(event['bytes_proof'] is None,'KV_MISDIRECT_SKIP_HAS_WRITE')
            else:
                b=event['bytes_proof'];verified=postwrite(p,b['old_source'],b['intended_source'],b['correct_destination'],
                    b['actual_source'],b['actual_destination'],b['recovery_snapshot_source'],b['recovery_snapshot_destination'])
                require(verified==b,'KV_MISDIRECT_BYTES_PROOF_CHANGED')
                if call['reader'].get('actual_cache_reader') is True:consumed.add(event['site'])
            proofs.append(event)
        require(found==set(calls) and consumed==sites,'KV_MISDIRECT_REAL_CONSUMPTION_REQUIRED')
    return dict(phase=report['phase'],proofs=proofs,sha256=fingerprint(proofs),binding_granted=False,qualification_granted=False)
