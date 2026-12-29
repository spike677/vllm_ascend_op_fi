"""msProbe statistics/mix. Only original JSON enters the statistic comparison."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re

TRIO=('dump.json','stack.json','construct.json')
PHASES=('baseline','active','restored')
FIELDS=('Max','Min','Mean','Norm')


def must(ok,reason):
    if not ok:
        raise ValueError(reason)


def raw(p):
    return json.loads(p.read_bytes())


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def numeric(node,prefix=''):
    if isinstance(node,list):
        for i,value in enumerate(node):
            yield from numeric(value,prefix+f'[{i}]')
    elif isinstance(node,dict):
        if 'shape' in node and 'dtype' in node:
            for k in FIELDS:
                yield prefix+'.'+k,node.get(k)
        else:
            for key,value in node.items():
                yield from numeric(value,prefix+'.'+key)


def comparison(b,f):
    result={'aligned':0,'unobservable':0,'changed':0,'nonfinite':0,'mismatch':0,'first':None}
    leaves=dict(numeric(f))
    for label,ref in numeric(b):
        obs=leaves.pop(label,'absent')
        if obs=='absent':
            result['mismatch']+=1
        elif ref is None or obs is None:
            result['unobservable']+=1
        elif any(type(x) not in (int,float) or not math.isfinite(x) for x in (ref,obs)):
            result['nonfinite']+=1
        else:
            result['aligned']+=1
            if abs(obs-ref)>1.e-8+1.e-5*abs(ref):
                result['changed']+=1
                if result['first'] is None:
                    result['first']=dict(field=label,before=ref,after=obs)
    result['mismatch']+=len(leaves)
    return result


def window(folder):
    dump,stack,graph=(raw(folder/x) for x in TRIO)
    must(dump['task']=='statistics' and dump['level']=='mix' and dump['framework']=='pytorch'
         and dump['data'] and stack and graph and not list(folder.rglob('*.pt')),'MIX')
    events=dump['data']
    must(any(x.startswith('Module.') for x in events),'NO_MODULES')
    seen={k for row in stack.values() if type(row)==list and row and type(row[0])==list
          for k in row[0] if type(k)==str}
    kinds={}
    for name in ('npu_dynamic_quant','npu_quant_matmul'):
        keys=[k for k in events if '.'+name+'.' in k and k.endswith('forward')]
        must(set(keys)<=seen and set(keys)<=graph.keys(),'TARGET_LINKS')
        kinds[name]=[(k,graph.get(k),events[k]) for k in keys]
    return dict(files={name:digest(folder/name) for name in TRIO},nodes=len(events),
                modules=sum(k.startswith('Module.') for k in events),
                **{k:len(v) for k,v in kinds.items()}),kinds


def scalar_steps(payload):
    scalars={}
    for kind,records in payload.items():
        for key,parent,record in records:
            layer=re.search(r'\.layers\.(\d+)\.self_attn\.',str(parent))
            must(layer is not None,'PARENT')
            layer=int(layer[1])
            role=('original' if kind=='npu_dynamic_quant' else
                  'index' if '.indexer.' in parent else 'main')
            node=(record['output'][1] if role=='original'
                  else record['input_kwargs']['pertoken_scale'])
            must(node['dtype']=='torch.float32' and node['shape'] and
                 all(type(node[k]) in (int,float) and math.isfinite(node[k]) for k in FIELDS),'SCALE_FIELDS')
            group=scalars.setdefault(layer,{})
            must(role not in group,'DUPLICATE_ROLE')
            if math.prod(node['shape'])==1:
                must(node['Min']==node['Max']==node['Mean']==node['Norm']>0,'SCALAR')
            group[role]=dict(key=key,columns=record['output'][0]['shape'][-1],
                             shape=node['shape'],**{k:node[k] for k in FIELDS})
    must(scalars and all(set(x)=={'original','index','main'} for x in scalars.values()),'EVENT_SET')
    return scalars


def inspect(root):
    table=[]
    pairs=[]
    chain=[]
    for rank in (0,1):
        folder=root/'scale-observation'/f'worker-{rank}'
        config=raw(folder/'config.json')
        opt=config['statistics']
        must(config['task']=='statistics' and config['level']=='mix' and
             config['async_dump'] is False and opt['summary_mode']=='statistics' and
             not opt.get('tensor_list') and not opt['scope'] and not opt['list'],'STAT_CONFIG')
        prev={}
        for generation in range(8):
            data={}
            for phase_index,phase in enumerate(PHASES):
                step=phase_index*8+generation
                source=folder/'observation'/f'step{step}'/f'rank{rank}'
                meta,payload=window(source)
                table.append(dict(phase=phase,rank=rank,step=step,generation=generation,
                                  prefill=generation==0,**meta))
                data[phase]=payload
                current=scalar_steps(payload)
                if generation:
                    must(current.keys()==prev[phase].keys(),'LAYER_DOMAIN')
                for layer,group in sorted(current.items()):
                    dq,main,index=(group[k] for k in ('original','main','index'))
                    must(all(dq[k]==index[k] for k in ('shape','Max','Min')),'CONTROL_SCALE')
                    if phase!='active':
                        must(all(dq[k]==main[k] for k in ('shape','Max','Min')),'ORIGINAL_SCALE')
                    if generation:
                        must(all(math.prod(n['shape'])==1 for n in (dq,main,index)),'DECODE')
                        row=dict(layer=layer,rank=rank,phase=phase,step=step,generation=generation,
                                 dq=dq['Max'],main=main['Max'],index=index['Max'])
                        if generation>=2:
                            donor=prev[phase][layer]['original']['Max']
                            row.update(previous=donor)
                            must(main['Max']==(donor if phase=='active' else dq['Max']),'DECODE_DONOR')
                        chain.append(row)
                prev[phase]=current
            for phase in PHASES[1:]:
                for kind,base in data['baseline'].items():
                    other=data[phase][kind]
                    aligned=len(base)==len(other) and all(
                        a[:2]==b[:2] and [x.get('shape') for x in a[2].get('input_args',[]) if type(x)==dict]
                        ==[x.get('shape') for x in b[2].get('input_args',[]) if type(x)==dict]
                        for a,b in zip(base,other))
                    summary=dict(rank=rank,generation=generation,kind=kind,phase=phase,
                                 baseline=len(base),observed=len(other),matched=bool(aligned and base))
                    if aligned and base:
                        spans=[]
                        for (label,parent,ref),(_,_,obs) in zip(base,other):
                            result=comparison(ref,obs)
                            if result['changed']:
                                spans.append(dict(operator=label,parent=parent,**result))
                        summary.update(first_visible=spans[0] if spans else None,
                                       changed_nodes=len(spans))
                    pairs.append(summary)
    return dict(protocol='msProbe statistics/mix',comparison_scope='two NPU API families only',
                tolerance='abs(obs-ref)>1e-8+1e-5*abs(ref)',steps=table,comparisons=pairs,
                scalar_chain=chain,first_decode_donor='requires prefill row sidecar')
