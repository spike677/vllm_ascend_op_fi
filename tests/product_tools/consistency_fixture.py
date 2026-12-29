"""Synthetic JSON evidence for registry tests only; never deployable qualification."""
import copy,json
from pathlib import Path
from dcatpfi_tools.records import sha_file,load


def write(root,record):
    def save(name,data):
        p=root/(name+'.json');p.write_text(json.dumps(data));return dict(path=p.name,sha256=sha_file(p))
    records=[];refs=[];scopes=[]
    for index,owner in enumerate(('a','b','b')):
        workers=[]
        for rank in (0,1):
            logits=[];hits=[];hidden=[]
            for q in range(8):
                for pos in range(4):
                    logical='q'+str(q);join=dict(logical_request=logical,generation_position=pos)
                    logits.append(dict(logical_request=logical,position=pos,statistics=dict(base_sha256='a'*64,fault_sha256='b'*64,fault_nonfinite=dict(nan=0,posinf=0,neginf=0))))
                    hits.append(dict(site='actual.module',call_serial=q*4+pos,applied=True,requests=[join]))
                    hidden.append(dict(requests=[join],tensors=[dict(sha256='c'*64)]))
            finite=dict(elements=5,nan=0,posinf=0,neginf=0)
            for call in hidden:
                for tensor in call['tensors']:tensor['nonfinite']=copy.deepcopy(finite)
            baseline=[dict(logical_request=r['logical_request'],position=r['position'],prefix_sha256='p',
                sha256='a'*64,nonfinite=copy.deepcopy(finite)) for r in logits]
            clean=[dict(logical_request=r['logical_request'],position=r['position'],prefix_sha256='p',
                statistics=dict(same_prefix=True,base_sha256='a'*64,fault_sha256='a'*64,
                    fault_nonfinite=copy.deepcopy(finite))) for r in logits]
            phases=[dict(phase='fault',logits=logits,hidden_calls=copy.deepcopy(hidden),
                hit_observations=[dict(status='ACTUAL_SITE_EVENTS',hits=hits)]),
                dict(phase='baseline',logits=baseline,hidden_calls=copy.deepcopy(hidden))]
            phases.extend(dict(phase=name,logits=copy.deepcopy(clean),hidden_calls=copy.deepcopy(hidden))
                for name in ('repeat1','off','health'))
            if record['mechanism']=='external.row12_lm_head_weight':
                o=phases[0]['hit_observations'][0]
                o.update(execution_scope='VOCABULARY_SHARDED_WEIGHT',vocab_ownership=dict(start=rank*100,end=(rank+1)*100,target_token_ids=[10,11,12],guard=rank==1))
                if rank:
                    o['ineligible_calls']=[dict(h,applied=False,failed=False,reason='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK') for h in o['hits']];o['hits']=[]
            workers.append(dict(rank=rank,retained_tensor_bytes=0,phases=phases))
        data={k:record[k] for k in ('mechanism','implementation_sha256','deployment_sha256')}
        data.update(cycle_index=index,owner=owner,workers=workers,worker_identity=[dict(rank=r,pid=r+100,process_start_identity=f'proc:fixture:{r+100}:10',worker_start_identity=f'w{r}') for r in (0,1)])
        records.append(data);refs.append(save('consistency-cycle'+str(index),data))
        counts=dict(observed=32,eligible=32,attempted=32,applied=32,changed=32,consumed=32,restored=32,failed=0)
        scopes.append(dict(index=index,owner=owner,worker_identity=data['worker_identity'],effect_raw=refs[-1],detached={'status':'detached'},evidence=dict(ranks=[dict(rank=r,owner=owner,counts=counts,consumer=True,bytes_restored=True,resources_zero=True,canary_exact=True) for r in (0,1)])))
        if record['mechanism']=='external.row12_lm_head_weight':
            guard=scopes[-1]['evidence']['ranks'][1]
            guard.update(counts=dict.fromkeys(counts,0),guard_reason='TARGET_VOCAB_ROWS_OWNED_BY_OTHER_RANK',target_token_ids=[10,11,12])
            guard['counts']['observed']=32
    metadata=load(Path(__file__).resolve().parents[2]/'dcatpfi_tools/metadata.json')['mechanisms']
    representative=next(m['mechanism'] for m in metadata if m['class_id']==record['class_id'])
    cross=[]
    for i in (0,1):
        data=copy.deepcopy(records[0]);data['mechanism']=representative
        if record['mechanism']=='external.row12_lm_head_weight' and representative!=record['mechanism']:
            for w in data['workers']:
                o=w['phases'][0]['hit_observations'][0]
                if o.get('ineligible_calls'):
                    o['hits']=[{k:v for k,v in dict(h,applied=True).items() if k not in ('reason','failed')} for h in o.pop('ineligible_calls')]
                o.pop('vocab_ownership',None);o.pop('execution_scope',None)
        data['worker_identity']=[dict(rank=r,pid=r+100+i*100,process_start_identity=f'proc:fixture:{r+100+i*100}:{10+i}',worker_start_identity=f'w{i}{r}') for r in (0,1)]
        cross.append(save('consistency-process'+str(i),data))
    bundle={k:record[k] for k in ('mechanism','class_id','implementation_sha256','deployment_sha256')}
    bundle.update(schema='dcat.tool_consistency.bundle.v1',cycles=refs,cross_process=cross,
        product_effect_raw=save('consistency-product',dict(scopes=scopes[:2],reopen_scope=scopes[2])))
    record['consistency']=save('consistency-bundle',bundle)
