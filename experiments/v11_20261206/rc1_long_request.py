"""Keep the 4096-token gate when an attributed nonfinite reply has no usage."""
import json
from pathlib import Path

def need(ok,reason):
    if not ok:raise ValueError('LONG_REQUEST_'+reason)

def usage(document):
    r=document['response'];count=r.get('usage',{}).get('prompt_tokens');tokens=document['request']['max_tokens']
    if type(count) is int:
        need(4096<count<=8192-tokens,'REAL_POSITION_THRESHOLD_NOT_CROSSED');return count
    f=r.get('fault',{})
    need(r.get('status')=='NONFINITE_RESULT' and 'usage' not in r and
         f.get('code')=='INJECTED_NONFINITE_LOGITS' and f.get('injection_attribution')=='PROVEN','MISSING_USAGE_UNPROVEN')
    return None

def position(event):
    allocation=event['allocation_block_size'];slot=event['source_slot']
    need(type(allocation) is int and allocation>0 and type(slot) is int and slot>=0,'SLOT_LAYOUT')
    groups={}
    for group,page in event['pages']:groups.setdefault(group,[]).append(page)
    page,offset=divmod(slot,allocation);values=set()
    for pages in groups.values():
        need(len(pages)==len(set(pages)),'DUPLICATE_PAGE')
        if page in pages:values.add(pages.index(page)*allocation+offset)
    need(len(values)==1,'AMBIGUOUS_SOURCE_POSITION');return values.pop()

def prove(document,baseline,trace,members):
    direct=usage(document)
    if direct is not None:return dict(prompt_tokens=direct,basis='actual_response_usage')
    count=usage(baseline);need(type(count) is int,'BASELINE_USAGE_REQUIRED')
    a={k:v for k,v in document['request'].items() if k!='request_id'};b={k:v for k,v in baseline['request'].items() if k!='request_id'}
    need(a==b,'PAIRED_REQUEST_CHANGED');need(trace is not None,'KV_TRACE_REQUIRED')
    prefix='cmpl-'+document['request']['request_id']+'-';proof=[];actual_ids=[]
    for rank in members:
        pages=trace['pages'].get(rank,trace['pages'].get(str(rank)));need(pages is not None,'RANK_MISSING')
        events=[e for p in pages for e in p['events'] if any(r.startswith(prefix) for r in e['request_ids']) and e['counts']['eligible']]
        need(events,'REQUEST_EVENTS_MISSING');positions=[];ids=set()
        for e in events:
            need(len(e['request_ids'])==1 and e['request_ids'][0].startswith(prefix),'FOREIGN_REQUEST')
            need(e.get('block_relation')=='cross_block' and e.get('role') in ('retained_old_source','wrong_destination'),'UNREVIEWED_LENGTH_PROOF')
            c=e['counts'];need(c['failed']==0 and c['applied']==c['consumed']==c['restored']==1,'UNRESTORED_EVENT')
            ids.update(e['request_ids']);positions.append(position(e))
        need(len(ids)==1 and min(positions)==count-1 and max(positions)<=count+document['request']['max_tokens']-2,'ACTUAL_POSITION_MISMATCH')
        actual_ids.append(ids);proof.append(dict(rank=rank,events=len(events),first_source_position=min(positions),last_source_position=max(positions)))
    need(all(ids==actual_ids[0] for ids in actual_ids),'RANK_REQUEST_MISMATCH')
    return dict(prompt_tokens=count,basis='paired actual usage plus same-request owned KV page positions',ranks=proof)

def check_cycle(unit,trace,members):
    unit=Path(unit);results=[]
    for tokens in (4,8):
        label='0-'+str(tokens);load=lambda p:json.loads(p.read_bytes())
        baseline=load(unit/'baseline'/(label+'.json'));fault=load(unit/'fault'/(label+'.json'))
        results.append(dict(label=label,baseline=prove(baseline,baseline,trace,members),fault=prove(fault,baseline,trace,members)))
    return dict(status='REAL_LONG_REQUESTS_PROVEN',records=results)
