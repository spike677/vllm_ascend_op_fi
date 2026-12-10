"""Join every observed DQ to its actual QMM readers; no injection qualification."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def view(tensor):
    fields=('storage_id','shape','stride','offset','dtype','device','version')
    assert all(k in tensor for k in fields),'TENSOR_METADATA_INCOMPLETE'
    return json.dumps([tensor[k] for k in fields],sort_keys=True)


def one(event,name):
    values=event['inputs'].get(name,[])
    assert len(values)==1,'QMM_ARGUMENT_AMBIGUOUS:'+name
    return values[0]


def owner(event,apis):
    def modules(value):
        if isinstance(value,dict):
            if 'module_site' in value:yield value['module_site']
            else:
                for child in value.values():yield from modules(child)
        elif isinstance(value,list):
            for child in value:yield from modules(child)
    current=event.get('parent_api_call');seen=set()
    while current in apis:
        assert current not in seen,'API_PARENT_CYCLE'
        seen.add(current);parent=apis[current]
        assert parent['frame']==event['frame'],'API_PARENT_FRAME_MISMATCH'
        if '.quant_method.' in parent.get('site',''):
            target=parent['site'].split('.quant_method.',1)[0]
            assert target in list(modules([parent.get('inputs'),parent.get('kwargs')])),'QMM_LAYER_ARGUMENT_UNPROVEN'
            return target
        current=parent.get('parent_api_call')
    raise AssertionError('QMM_OWNER_API_UNPROVEN')


def correlate(events,rank):
    assert events and [e['sequence'] for e in events]==list(range(len(events))),'EVENT_SEQUENCE_INCOMPLETE'
    assert all(e['rank']==rank for e in events),'EVENT_RANK_MISMATCH'
    apis={e['call_id']:e for e in events if e['kind']=='api_begin'}
    producers=[];index={};unmatched=[];readers=[]
    for event in events:
        if event['kind']!='operator':continue
        if event['name']=='npu::npu_dynamic_quant':
            assert len(event['outputs'])==2,'DQ_RETURN_SHAPE'
            pair=event['outputs'];key=(event['frame'],view(pair[0]),view(pair[1]))
            assert key not in index,'DQ_PAIR_REUSED_IN_FRAME'
            value=dict(rank=rank,frame=event['frame'],producer_sequence=event['sequence'],
                producer_call_id=event['call_id'],quantized=pair[0],scale=pair[1],readers=[])
            producers.append(value);index[key]=value
        elif event['name']=='npu::npu_quant_matmul':
            key=(event['frame'],view(one(event,'x1')),view(one(event,'pertoken_scale')))
            producer=index.get(key)
            if producer is None:
                unmatched.append(dict(sequence=event['sequence'],frame=event['frame']))
                continue
            site=owner(event,apis)
            proof=dict(sequence=event['sequence'],call_id=event['call_id'],site=site,
                actual_scalar_options_recorded=event.get('actual_options_complete') is True)
            assert proof['sequence']>producer['producer_sequence'],'CONSUMER_BEFORE_PRODUCER'
            producer['readers'].append(proof);readers.append(proof)
    assert producers and not unmatched,'UNMATCHED_QUANT_CONSUMERS'
    assert len({r['sequence'] for r in readers})==len(readers),'CONSUMER_COUNTED_TWICE'
    for producer in producers:
        joined=producer['readers'];sites=[r['site'] for r in joined]
        assert len(joined)==2 and len(set(sites))==2,'TWO_DISTINCT_READERS_PER_PRODUCTION_REQUIRED'
        main=[s for s in sites if s.endswith('.self_attn.qkv_proj')]
        assert len(main)==1,'MAIN_QKV_REQUIRED'
        prefix=main[0].removesuffix('.qkv_proj')
        assert set(sites)=={main[0],prefix+'.indexer.index_qk_proj'},'SAME_LAYER_INDEXER_REQUIRED'
        producer['observed_last_reader_sequence']=max(r['sequence'] for r in joined)
        producer['source_and_read_views_identical']=True
    return dict(rank=rank,producers=producers,production_calls=len(producers),consumer_calls=len(readers),
        observed_pair_association='EVERY_PRODUCTION_JOINED_TO_TWO_SAME_LAYER_READERS',
        injected_consumption_proven=False,lifetime_under_mutation_proven=False,
        scalar_options_complete=all(r['actual_scalar_options_recorded'] for r in readers))


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    from review_three_channel_capture import review
    original=review(a.root)  # checks complete pages, sealed manifest, rank set and teardown
    events={0:[],1:[]}
    for page in sorted(a.root.glob('capture-page-*.json')):
        for row in json.loads(page.read_bytes())['ranks']:events[row['rank']].extend(row['events'])
    inventory=[]
    for rank in json.loads((a.root/'survey-before.json').read_bytes())['ranks']:
        modules=rank['model_capabilities']['modules']
        projections=[dict(path=m['path'],type=m['type'],geometry=m.get('geometry'),
            parameters=m.get('parameters'),quantization_scheme=m.get('quantization',{}).get('scheme'))
            for m in modules if m['path'].endswith(('.self_attn.o_proj','.self_attn.qkv_proj','.self_attn.indexer.index_qk_proj'))]
        inventory.append(dict(rank=rank['rank'],projections=projections))
    result=dict(schema='p3.shared-quant-observed-calls.v1',raw_manifest_sha256=sha(a.root/'SHA256SUMS.json'),
        reviewer_sha256=sha(Path(__file__)),
        original_review_status=original['status'],ranks=[correlate(events[r],r) for r in (0,1)],
        inventory_source_sha256=sha(a.root/'survey-before.json'),projection_inventory=inventory,
        qualification_granted=False,injection_allowed=False,
        limitations=['只证明原流程的逐调用同视图关联；尚未注入',
            'version=null 的数据不能证明期间无写入；实际 scalar options 未完整记录',
            '注入适配仍需共享对象只改一次、统一计数、最后读者完成再恢复；单支独立副本',
            '本次观测的每层两个读者不推广到融合分支、其他 shape 或 EP'])
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(ranks=[{k:r[k] for k in ('rank','production_calls','consumer_calls','observed_pair_association','scalar_options_complete')} for r in result['ranks']],injection_allowed=False)))


if __name__=='__main__':main()
