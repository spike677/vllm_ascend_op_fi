"""Read-only host review of actual TP8 + EP8 membership and installed runner identity."""
import json
import urllib.request
from pathlib import Path
import argparse

MEMBERS=list(range(8))
PARALLEL='d9b10ad56833ebc08a753e1a050ef0989c30d4134021b7b7b00150b7bd01adc6'
RUNNER='7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e'
ZERO='active_hooks kv_leases method_pins snapshots native_regions hccl_state hccl_buffer_bytes pending'.split()

def require(ok,code):
    if not ok:raise ValueError(code)

def ranks(raw):
    rows=raw['results']
    require(len(rows)==8 and all(type(r['rank']) is int and r['ok'] is True for r in rows)
            and sorted(r['rank'] for r in rows)==MEMBERS,'CONTROL_INCOMPLETE_OR_REFUSED')
    return {r['rank']:r['value'] for r in rows}

def review(raw,previous=None):
    records=ranks(raw)
    boots={}
    for rank,v in records.items():
        require(v['rank']==rank and v['control']==MEMBERS and v['qualification_granted'] is False,
                'CONTROL_IDENTITY_MISMATCH')
        boot=v['boot_id']
        require(isinstance(boot,str) and boot and boot not in boots.values(),'WORKER_BOOT_ID_INVALID')
        boots[str(rank)]=boot
        require(v['protocol']=='stored_batch' and v['source']['status']=='SOURCE_PROVEN','V1_NOT_PROVEN')
        checks=v['source']['checks']
        require(sorted(c['method'] for c in checks)==['execute_model','sample_tokens'],'V1_METHOD_MISSING')
        for c in checks:
            require(c['binding']['admissible'] is True and
                    any(p.get('admissible') is True and p.get('actual_sha256')==RUNNER
                        for p in c['source']),'V1_BINDING_CHANGED')
        for key in ('tp','ep'):
            g=v['topology'][key]
            require(g['status']=='known','MISSING_'+key)
            val=g['value'];e=g['evidence']
            require(val['members']==MEMBERS and val['local_rank']==rank and val['rank']==rank
                    and val['source']=='runtime_group' and e['process_group_checked'] is True
                    and e['api']=='get_'+key+'_group' and e['source']['actual']==PARALLEL,
                    'UNPROVEN_GROUP_'+key)
        a=v['audit']
        require(a['rank']==rank and a['control_members']==a['data_members']==MEMBERS and
                a['owner'] is None and a['recovery_required'] is False and
                all(type(a[k]) is int and a[k]==0 for k in ZERO),'AUDIT_NOT_IDLE')
    if previous is not None:require(boots==previous,'WORKER_REPLACED')
    return boots

def post(path,payload,output):
    data=json.dumps(payload,allow_nan=False).encode()
    req=urllib.request.Request('http://127.0.0.1:19350'+path,data,{'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=600) as resp:
        raw=resp.read()
    with output.open('xb') as f:f.write(raw)
    return json.loads(raw)

def snapshot(root,key,previous=None):
    raw=post('/collective_rpc',dict(method='demoncat_b3',args=['deployment_observation',{}],timeout=300),root/(key+'.json'))
    return review(raw,previous)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('output',type=Path)
    root=ap.parse_args().output
    root.mkdir(parents=True,exist_ok=False)
    result=dict(qualification_granted=False,status='STOP')
    try:
        listing=post('/b3/control',dict(action='list',payload={}),root/'list.json')
        require(listing['exit_code']==0,'LIST_REJECTED')
        boots=snapshot(root,'first')
        snapshot(root,'second',boots)
        result.update(status='CONTROL_OBSERVED',boot_ids=boots)
        print('CONTROL_OBSERVED TP8 EP8 V1')
    except Exception as exc:
        result.update(reason=str(exc)[:240])
        raise
    finally:
        (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
