"""Position selection for explicit administrative trials. Never grants qualification."""
import re
YES,NO,UNKNOWN='SATISFIED','VIOLATED','UNKNOWN'
MATCHED,INCOMPATIBLE,NO_MATCHER,NOT_APPLICABLE='MATCHED','INCOMPATIBLE','NO_MATCHER','NOT_APPLICABLE'
GENERIC=('executed','representation','recovery')
MECHANISM=('component_protocol','producer_consumer','sharing','unique_boundary','lifecycle_recovery')
FLOAT={'bfloat16','float16','float32'}
DYNAMIC='decoder.dynamic_quant_projection'

def gate(checks):
    if set(checks) not in (set(GENERIC),set(MECHANISM)) or not set(checks.values())<={YES,NO,UNKNOWN}:
        raise ValueError('INCOMPLETE_SITE')
    return NO if NO in checks.values() else UNKNOWN if UNKNOWN in checks.values() else YES

def diverse(ranked, count=3):
    todo=[x for x in ranked if x['state']!=NO]
    layers,kinds,selected=set(),set(),[]
    while todo and len(selected)<count:
        def score(x):
            return (x['state']!=YES,x.get('heavy',False),x.get('layer') in layers,x.get('kind') in kinds,x.get('priority',0),x['site'])
        s=min(todo,key=score)
        todo.remove(s)
        layers.add(s.get('layer'))
        kinds.add(s.get('kind'))
        selected.append(s['site'])
    return selected

def evaluate(sites):
    if not sites:raise ValueError('NO_SITE_EVALUATION')
    for row in sites:row['state']=gate(row['checks'])
    ranked=sorted(sites,key=lambda r:([YES,UNKNOWN,NO].index(r['state']),r.get('priority',0),r['site']))
    choices=diverse(ranked)
    return dict(state=ranked[0]['state'],candidate=bool(choices),selected=choices[0] if choices else None,
                trials=choices,sites=ranked)

def check(flag):return UNKNOWN if flag is None else YES if flag else NO
def first(value):
    while isinstance(value,list):value=value[0] if value else None
    return value if isinstance(value,dict) else {}

def generic(site,executed,layout,recovery,priority=0):
    return dict(site=site,priority=priority,checks=dict(zip(GENERIC,map(check,(executed,layout,recovery)))))
def component(site,present,consumer=None,sharing=None,unique=None,recovery=None):
    return dict(site=site,checks=dict(zip(MECHANISM,map(check,(present,consumer,sharing,unique,recovery)))))
def all_ranks(values):return False if False in values else None if None in values else True


from .position_adapter import candidates, predict, check_rules
