"""Independent offline byte and census review, never grants qualification."""
import collections
import hashlib
import json
from pathlib import Path
import sys


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def review(root):
    root = Path(root)
    state = json.loads((root/'state.json').read_bytes())
    original = json.loads((root/'SHA256SUMS.json').read_bytes())
    for name, expected in original.items():
        assert sha(root/name) == expected, ('ORIGINAL_CHANGED', name)
    assert state['window_closed'] and state['isolation_removed']
    result = dict(kind=state['kind'], status=state['status'], original_files=len(original),
                  originals_manifest_sha256=sha(root/'SHA256SUMS.json'),
                  window_seconds=state['seconds'], qualification_granted=False)
    if state['status'] != 'COLLECTED':
        result['first_error'] = state.get('first_error')
        return result
    pairs = [('pass1', 'pass2')]
    if state['passes'] == 3: pairs += [('pass2', 'pass3'), ('pass1', 'pass3')]
    outcomes = []
    for a, b in pairs:
        changed = []; positions = total = 0; answers = []
        for i in range(16):
            responses = [json.loads((root/('%s-%02d-response.json' % (p,i))).read_bytes()) for p in (a,b)]
            if responses[0]['choices'] != responses[1]['choices']: answers.append(i)
            for rank in (0,1):
                dirs = [root/'logits'/('%s-%02d' % (p,i))/('rank'+str(rank)) for p in (a,b)]
                traces = [json.loads((d/'manifest.json').read_bytes()) for d in dirs]
                for trace, response in zip(traces, responses):
                    assert trace['removed'] and not trace['errors']
                    assert len(trace['events']) >= response['usage']['completion_tokens']
                    assert all(e['rows'] for e in trace['events'])
                if len(traces[0]['events']) != len(traces[1]['events']):
                    changed.append(dict(request=i,rank=rank,computed_counts=[len(t['events']) for t in traces]));positions+=1
                for j,(u,v) in enumerate(zip(traces[0]['events'],traces[1]['events'])):
                    p,q=dirs[0]/u['file'],dirs[1]/v['file']
                    assert sha(p)==u['sha256'] and sha(q)==v['sha256']
                    total+=1
                    if p.read_bytes()!=q.read_bytes() or u['shape']!=v['shape'] or u['dtype']!=v['dtype']:
                        positions+=1;changed.append(dict(request=i,rank=rank,position=j))
        outcomes.append(dict(pair=[a,b],answer_differences=answers,logits_positions=total,
                            differing_positions=positions,difference_fraction=positions/total,changed=changed))
    trace_metadata=[]
    for manifest in sorted((root/'logits').glob('*/rank*/manifest.json')):
        trace=json.loads(manifest.read_bytes())
        trace_metadata.append(dict(label=manifest.parent.parent.name,rank=trace['rank'],calls=len(trace['events']),
            nonfinite=sum(not e['finite'] for e in trace['events']),
            row_statuses=dict(collections.Counter(e['rows']['status'] for e in trace['events'])),
            token_row_statuses=dict(collections.Counter(e['rows'].get('token_row_status','UNKNOWN') for e in trace['events']))))
    result['trace_metadata']=trace_metadata
    result['nonfinite_positions']=sum(x['nonfinite'] for x in trace_metadata)
    result['position_accounting']=[json.loads(p.read_bytes()) for p in sorted(root.glob('*-position-accounting.json'))]
    result['determinism']=outcomes
    result['deterministic']=all(not x['differing_positions'] and not x['answer_differences'] for x in outcomes)
    survey=json.loads((root/'survey-before.json').read_bytes())
    assert survey['status']=='READONLY_COMPLETE' and survey['members']==[0,1]
    result['inventory']=[]
    for rank in survey['ranks']:
        inventory=rank['model_capabilities']; modules=inventory['modules']
        features={}
        for key, feature in inventory['features'].items():
            value=feature.get('value')
            features[key]=dict(status=feature.get('status'),reason=feature.get('reason'))
            if isinstance(value,(str,int,float,bool,type(None))):features[key]['value']=value
            else:features[key].update(value_type=type(value).__name__,value_items=len(value),
                source='survey-before.json:ranks[%s].model_capabilities.features.%s' % (rank['rank'],key))
        topology={key:{field:group.get(field) for field in ('status','value','reason')}
                  for key,group in inventory['topology'].items()}
        result['inventory'].append(dict(rank=rank['rank'],modules=len(modules),config=inventory['config'],
            features=features,topology=topology,
            quantization=collections.Counter(m['quantization']['scheme'] for m in modules if m['quantization']),
            public_name_states=rank['deployment']['name_states']))
    events={0:[],1:[]}
    for p in sorted(root.glob('capture-page-*.json')):
        for row in json.loads(p.read_bytes())['ranks']:
            assert row['cursor']==len(events[row['rank']]),'PAGE_GAP_OR_DUPLICATE'
            events[row['rank']]+=row['events']
    result['capture']=[]
    stop=json.loads((root/'capture-stop.json').read_bytes())
    for row in stop['ranks']:
        ev=events[row['rank']]; assert len(ev)==row['total_events']
        assert [x['sequence'] for x in ev]==list(range(len(ev)))
        operators=collections.Counter(x.get('operator',x.get('name','UNKNOWN')) for x in ev if x['kind']=='operator')
        result['capture'].append(dict(rank=row['rank'],events=len(ev),complete=row['complete'],errors=row['errors'],
            truncated=row['truncated'],frames=row['observed_frames'],kinds=collections.Counter(x['kind'] for x in ev),
            operators=operators,prepared_rows=[x for x in ev if x['kind']=='prepared_request_rows']))
    engine=[]
    for p in (root/'engine-events').glob('*.jsonl'):
        engine += [json.loads(line) for line in p.read_text().splitlines()]
    result['engine_events']=dict(count=len(engine),installed_methods=collections.Counter(x.get('method') for x in engine if x['phase']=='installed'),
        executed_methods=collections.Counter(x.get('method') for x in engine if x['phase']=='before'),
        raised=[x for x in engine if x['phase']=='raised'],
        deferred_nonzero=[x for x in engine if x.get('state',{}).get('deferred_frees')])
    post_equal=[]
    for rank in (0,1):
        dirs=[root/'logits'/label/('rank'+str(rank)) for label in ('pass2-00','post-survey-00')]
        traces=[json.loads((d/'manifest.json').read_bytes()) for d in dirs]
        post_equal.append(len(traces[0]['events'])==len(traces[1]['events']) and all(
            (dirs[0]/a['file']).read_bytes()==(dirs[1]/b['file']).read_bytes()
            for a,b in zip(traces[0]['events'],traces[1]['events'])))
    result['after_capture_logits_match']=all(post_equal)
    result['runner_identity_unchanged']=json.loads((root/'runner-identity-before.json').read_bytes())==json.loads((root/'runner-identity-after.json').read_bytes())
    result['isolation_restoration']=json.loads((root/'isolation-restoration.json').read_bytes())
    result['process_tree_path']='ready-process-tree.txt'
    result['npu_processes_path']='ready-npu.txt'
    return result


if __name__=='__main__':
    print(json.dumps(review(sys.argv[1]),ensure_ascii=False,indent=2))
