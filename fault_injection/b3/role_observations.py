"""Frame-local candidate dataflow from read-only events, not consumer proof.

No operator name grants a role here. INT8 value + floating row scale produced
from the same floating matrix, and both exact views entering a matrix-shaped
operation, nominate a candidate. The provider and Consumption still decide
whether that candidate can be bound and validated.
"""
from collections import defaultdict
import hashlib,json,math


def tensors(value):
    if type(value) is dict:
        if 'storage_id' in value:yield value
        else:
            for child in value.values():yield from tensors(child)
    elif type(value) in (tuple,list):
        for child in value:yield from tensors(child)


def view(t):
    return (t['storage_id'],tuple(t['shape']),tuple(t['stride']),t['offset'],t['dtype'],t.get('device'),t.get('version'))


def floating(t):return t.get('dtype') in ('torch.float16','torch.bfloat16','torch.float32')


def candidate_facts(events,*,complete,rank):
    if complete is not True:raise ValueError('P3_ROLE_CAPTURE_INCOMPLETE')
    if len(events)>100000:raise ValueError('P3_ROLE_CAPTURE_BUDGET')
    if [e['sequence'] for e in events]!=list(range(len(events))):raise ValueError('P3_ROLE_CAPTURE_SEQUENCE')
    if any(e.get('rank',rank)!=rank for e in events):raise ValueError('P3_ROLE_CAPTURE_RANK')
    facts=defaultdict(lambda:dict(quantized_dtype='torch.int8',scale_present=True,
        matrix_reader_candidate=False,real_consumer_proven=False,qualification_granted=False,edges=[],edge_count=0,omitted_edges=0))
    producers=[];apis={};frame=None
    def site(event):
        parent=event.get('parent_api_call');seen=set()
        while parent is not None and parent in apis and parent not in seen:
            seen.add(parent);api=apis[parent];path=api.get('site','')
            if '.quant_method.' in path:return path.split('.quant_method.',1)[0]
            parent=api.get('parent_api_call')
        stack=event.get('module_stack',[])
        return stack[-1] if stack else None
    for e in events:
        if e.get('frame')!=frame:
            frame=e.get('frame');producers=[];apis={}
        if e['kind']=='api_begin':apis[e['call_id']]=e
        if e['kind']!='operator' or frame is None:continue
        inputs=list(tensors(e.get('inputs')));outputs=list(tensors(e.get('outputs')))
        keys={view(t) for t in inputs};where=site(e)
        written={t['storage_id'] for a in e.get('arguments',[]) if a.get('write_alias') for t in tensors(e.get('inputs',{}).get(a['name']))}
        if written:producers=[p for p in producers if not ({p['q'][0],p['s'][0]} & written)]
        for p in producers:
            if p['q'] not in keys or p['s'] not in keys or where is None:continue
            q=p['shape']
            weights=[t for t in inputs if t['dtype']=='torch.int8' and len(t['shape'])==2 and view(t)!=p['q'] and q[-1] in t['shape']]
            matching=[t for t in outputs if floating(t) and len(t['shape'])==2 and t['shape'][0]==q[0]
                      and any(t['shape'][-1] in w['shape'] for w in weights)]
            if weights and matching and not written:
                facts[where]['matrix_reader_candidate']=True
                facts[where]['edge_count']+=1
                edge=dict(rank=rank,frame=frame,producer_sequence=p['sequence'],reader_sequence=e['sequence'],
                    producer_operator=p['operator'],reader_operator=e.get('name'),producer_site=p['site'],reader_site=where,
                    quantized_view=list(p['q']),scale_view=list(p['s']),
                    reader_schema_sha256=hashlib.sha256(e.get('schema','').encode()).hexdigest())
                if len(facts[where]['edges'])<8:facts[where]['edges'].append(edge)
                else:facts[where]['omitted_edges']+=1
        # No alias-return or in-place producer can establish fresh provenance.
        if written or any(r.get('has_alias') for r in e.get('returns',[])):continue
        qs=[t for t in outputs if t['dtype']=='torch.int8' and len(t['shape'])==2]
        scales=[t for t in outputs if floating(t)]
        if len(qs)!=1 or len(scales)!=1:continue
        q,scale=qs[0],scales[0]
        if math.prod(scale['shape'])!=q['shape'][0] or scale['shape'] not in ([q['shape'][0]],[q['shape'][0],1]):continue
        if not any(floating(t) and t['shape']==q['shape'] for t in inputs):continue
        if len(producers)>=4096:raise ValueError('P3_ROLE_FRAME_PAIR_BUDGET')
        producers.append(dict(q=view(q),s=view(scale),shape=q['shape'],sequence=e['sequence'],operator=e.get('name'),site=where))
    return dict(facts)


def startup_observations(environ,rank):
    """Read SHA-pinned retained observations; these supply candidates only."""
    from pathlib import Path
    template=environ.get('DCAT_B3_ROLE_OBSERVATIONS')
    digests=environ.get('DCAT_B3_ROLE_OBSERVATIONS_SHA256')
    if template is None and digests is None:return None
    if not template or not digests or type(rank) is not int:raise ValueError('P3_ROLE_OBSERVATION_IDENTITY_REQUIRED')
    expected=json.loads(digests)
    if type(expected) is not dict or str(rank) not in expected:raise ValueError('P3_ROLE_OBSERVATION_RANK_SHA')
    path=Path(template.replace('{rank}',str(rank)))
    if path.stat().st_size>64*1024*1024:raise ValueError('P3_ROLE_OBSERVATION_FILE_BUDGET')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected[str(rank)]:raise ValueError('P3_ROLE_OBSERVATION_FILE_SHA')
    value=json.loads(raw)
    if type(value) is not dict or set(value)!={'schema','rank','complete','events'} or value['schema']!='dcat.role-observations.v1':
        raise ValueError('P3_ROLE_OBSERVATION_SCHEMA')
    if value['rank']!=rank:raise ValueError('P3_ROLE_CAPTURE_RANK')
    return value
