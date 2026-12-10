"""Review separate channels and observed dataflow; never infer qualification."""
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def tensors(value):
    if isinstance(value, dict):
        if 'storage_id' in value:yield value
        else:
            for child in value.values():yield from tensors(child)
    elif isinstance(value, list):
        for child in value:yield from tensors(child)


def view(value):
    return (value['storage_id'],tuple(value['shape']),tuple(value['stride']),value['offset'],
            value['dtype'],value.get('version'))


def analyze(events, rank):
    assert [e['sequence'] for e in events]==list(range(len(events))), 'EVENT_SEQUENCE_GAP'
    assert all(e['rank']==rank for e in events), 'EVENT_RANK_MISMATCH'
    begins={};completed=set();api_sites=Counter();nested=defaultdict(Counter)
    output_views={};edges=[];previous_frame=None
    for event in events:
        frame=event.get('frame')
        if frame!=previous_frame:
            output_views.clear();previous_frame=frame
        if event['kind']=='api_begin':
            key=event['call_id'];assert key not in begins, 'API_CALL_ID_REUSED'
            begins[key]=event;api_sites[event['site']]+=1
        if event['kind'] in ('api_end','api_error'):
            key=event['call_id'];assert key in begins and key not in completed, 'API_CALL_JOIN_INVALID'
            assert begins[key]['frame']==frame and begins[key]['site']==event['site'], 'API_FRAME_SITE_MISMATCH'
            completed.add(key)
        if event['kind']=='operator':
            parent=event.get('parent_api_call')
            if parent is not None:
                assert parent in begins and begins[parent]['frame']==frame, 'OPERATOR_PARENT_UNPROVEN'
                nested[begins[parent]['site']][event['name']]+=1
        if event['kind'] in ('operator','api_begin'):
            for value in tensors(event.get('inputs')):
                source=output_views.get(view(value))
                if source is not None:
                    edges.append(dict(frame=frame,producer_sequence=source['sequence'],
                        consumer_sequence=event['sequence'],producer_site=source.get('site',source.get('name')),
                        consumer_site=event.get('site',event.get('name')),consumer_channel=event['channel'],
                        dtype=value['dtype'],shape=value['shape'],relation='EXACT_VIEW_OBSERVED_NOT_CONSUMPTION_PROOF'))
        # Mutation invalidates older observations. New output observations
        # follow the write; aliased or partial views are not guessed equal.
        if any(a.get('write_alias') for a in event.get('arguments',[])):
            storage_ids={v['storage_id'] for v in tensors(event.get('inputs'))}
            output_views={k:v for k,v in output_views.items() if k[0] not in storage_ids}
        for value in tensors(event.get('outputs')):
            output_views[view(value)]=event
    assert set(begins)==completed, 'API_CALL_NOT_CLOSED'
    return dict(rank=rank,channels=dict(Counter(e['channel'] for e in events)),api_calls=dict(api_sites),
        operators_inside_api={site:dict(counts) for site,counts in nested.items()},dataflow=edges,
        injection_allowed=False,consumption_proven=False)


def review(root):
    root=Path(root)
    source=Path(__file__).resolve().parents[1]/'experiments/v2_readonly_20261209/review_window.py'
    spec=importlib.util.spec_from_file_location('v2_independent_review',source)
    base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
    checked=base.review(root)
    assert checked['status']=='COLLECTED', 'READONLY_WINDOW_NOT_COLLECTED'
    events={0:[],1:[]}
    for path in sorted(root.glob('capture-page-*.json')):
        for row in json.loads(path.read_bytes())['ranks']:
            expected=row.pop('sha256')
            actual=hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False).encode()).hexdigest()
            assert actual==expected, 'CAPTURE_PAGE_SHA_CHANGED'
            assert row['complete'] and row['cursor']==len(events[row['rank']]), 'INCOMPLETE_OR_DUPLICATE_PAGE'
            events[row['rank']].extend(row['events'])
    checked['three_channels']=[analyze(events[r],r) for r in (0,1)]
    return checked


if __name__=='__main__':
    result=review(sys.argv[1]);Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
