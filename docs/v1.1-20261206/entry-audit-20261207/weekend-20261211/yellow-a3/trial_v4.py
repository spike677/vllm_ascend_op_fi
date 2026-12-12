"""Two predeclared transient V4 trials. No retries, reset or service restart."""
from control_v4 import json,Path,require,ranks,snapshot,post
import argparse,uuid,hashlib

NAMES=('generic.logits.random','b3.row38.communication_quant.entry')
def digest(value):
    return hashlib.sha256(json.dumps(value,allow_nan=False,sort_keys=True).encode()).hexdigest()

def verify(rows,owner,name,recipe_hash):
    evidence=[]
    for rank,v in rows.items():
        require(v['rank']==rank and v['owner']==owner and v['recipe']['name']==name and
                v['recipe_sha256']==recipe_hash and not v['failure'],'RANK_IDENTITY_OR_FAILURE')
        require(len(v['targets'])==1 and v['request_count']==len(set(v['requests']))==2
                and v['frame_count']==8,'REQUEST_FRAME_MISMATCH')
        target=v['targets'][0]
        n=target['applied']
        require(n>0 and target['consumed']==n and target['failed']==0,'CONSUMPTION_UNPROVEN')
        require(any(e['changed_elements']>0 for e in target['effect']),'NO_NUMERIC_EFFECT')
        evidence.append((v['requests'],v['generation'],n))
    require(all(x==evidence[0] for x in evidence),'ASYMMETRIC_WORKER_RECEIPTS')
    return evidence[0]

def run(path,name):
    path.mkdir(parents=True,exist_ok=False)
    state=dict(name=name,phase='list',status='STOP',qualification_granted=False)
    def mark(phase):
        state['phase']=phase
        (path/'summary.json').write_text(json.dumps(state,indent=2)+'\n')
    def control(action,**payload):
        mark(action)
        result=post('/b3/control',dict(action=action,payload=payload),path/(action+'.json'))
        require(result['exit_code']==0,action.upper()+'_REFUSED_CHECK_RAW')
        return result
    def infer(key):
        mark(key)
        payload=dict(model='acceptance',prompt='Sort 91, 17, 63, 4, 28. Reply with the sorted list.',temperature=0,
                     seed=42,ignore_eos=True,max_tokens=4,logprobs=5,stream=False)
        (path/(key+'-request.json')).write_text(json.dumps(payload)+'\n')
        choices=post('/v1/completions',payload,path/(key+'.json'))['choices']
        require(len(choices)==1 and len(choices[0]['logprobs']['token_logprobs'])==4,'BAD_RESPONSE')
        state[key]=digest(choices)
        return state[key]
    def members(data):
        return ranks(dict(results=data['ranks']))
    try:
        configs=members(control('list'))
        boots=snapshot(path,'initial')
        hashes=set()
        for i,c in configs.items():
            require(boots[str(i)]==c['boot_id'] and c['model_step_observer'],'NOT_BOUND')
            recipe=c['recipes'][name]
            require(recipe['supported'] is True and recipe['recipe']['name']==name,'NOT_AVAILABLE_ON_ALL_WORKERS')
            hashes.add(recipe['recipe_sha256'])
        require(len(hashes)==1,'ASYMMETRIC_RECIPE')
        recipe_hash=hashes.pop()
        before=infer('before')
        owner='v4-'+uuid.uuid4().hex
        state.update(owner=owner,recipe_sha256=recipe_hash)
        active=control('enable',owner=owner,name=name)
        try:
            enabled=members(active)
            require(all(v['owner']==owner and v['recipe_sha256']==recipe_hash for v in enabled.values()),'OWNER_MISMATCH')
            changed=infer('active')
            status=members(control('status'))
        finally:
            cleaned=control('clean',owner=owner,name=name)
            final=members(cleaned)
            require(cleaned['service_healthy'] is True and cleaned['recovery_proven'] is True and
                    all(v['restored'] is True for v in final.values()),'RECOVERY_NOT_CONFIRMED')
            snapshot(path,'after-clean',boots)
            state['clean_verified']=True
        restored=infer('restored')
        snapshot(path,'end',boots)
        mark('review')
        require(restored==before,'RESTORED_CHOICES_DIFFER')
        require(changed!=before,'NO_VISIBLE_CHOICES_EFFECT')
        receipt=verify(status,owner,name,recipe_hash)
        require(verify({i:v['final'] for i,v in final.items()},owner,name,recipe_hash)==receipt,'FINAL_RECEIPT_DIVERGED')
        state.update(status='TRIAL_PASSED',calls_per_worker=receipt[2],recovery='DETACHED_AND_CHOICES_RESTORED')
        mark('done')
    except Exception as exc:
        state.update(error=str(exc)[:250],instruction='Stop this trial and retain evidence. Isolate on unknown state.')
        mark(state['phase'])
        raise
    print(json.dumps(state,indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('name',choices=NAMES)
    parser.add_argument('output',type=Path)
    args=parser.parse_args()
    run(args.output,args.name)
