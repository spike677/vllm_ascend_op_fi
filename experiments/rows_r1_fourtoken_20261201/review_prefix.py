"""Read original 16-token receipts; never relabel them as new 4-token runs."""
import argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--evidence-root',type=Path,required=True);a=p.parse_args()
rows=[];originals={}
for attempt in ('h7','h13','h17','h19'):
    path=a.evidence_root/attempt/'evidence/report.json';raw=path.read_bytes();r=json.loads(raw)
    originals[attempt]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    for variant,report in r.get('reports',{('row38_entry_int8' if attempt=='h7' else 'row38_hccl_int8'):r}).items():
        for scope in report['scopes']:
            assert scope['recovery_exact']
            for n,f,o,h in zip(*(scope[k]['trace'] for k in ('normal','fault','off','health'))):
                assert n['rank']==f['rank']==o['rank']==h['rank']
                assert len(n['logits'])>=4 and len(f['logits'])>=4
                assert n['logits'][:4]==o['logits'][:4]==h['logits'][:4]
                positions=[]
                for i in range(4):
                    nn=n['logits'][i][0];ff=f['logits'][i][0]
                    changed=None
                    if ff['finite']:
                        a_values={x['token_id']:x['logprob'] for x in nn['fixed_token_logprobs']}
                        b_values={x['token_id']:x['logprob'] for x in ff['fixed_token_logprobs']}
                        assert a_values.keys()==b_values.keys()
                        changed=sum(a_values[k]!=b_values[k] for k in a_values)
                    positions.append(dict(position=i+1,logits_sha_changed=nn['sha256']!=ff['sha256'],fault_finite=ff['finite'],fixed_token_logprobs_changed=changed))
                assert any(not x['fault_finite'] or x['fixed_token_logprobs_changed']>0 for x in positions)
                rows.append(dict(attempt=attempt,variant=variant,owner=scope['owner'],rank=n['rank'],positions=positions,off_health_prefix_exact=True))
result=dict(status='ALL_VARIANTS_EFFECT_VISIBLE_WITHIN_FIRST_FOUR_POSITIONS',scope='PREFIX_REVIEW_OF_ORIGINAL_16_TOKEN_RUNS_NOT_NEW_4_TOKEN_ACCEPTANCE',originals=originals,rows=rows,new_npu_run=False)
(HERE/'first-four-evidence.json').write_bytes((json.dumps(result,indent=2)+'\n').encode())
print(result['status'],len(rows),'owner/rank rows')
