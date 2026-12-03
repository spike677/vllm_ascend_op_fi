"""Range observations selected by class AND frozen deployment, never qualification."""
import argparse,json
from pathlib import Path

def profile(record):
    r=record['environment']['range']
    if r['image_grid'] is not None:return 'vision'
    if r['max_num_seqs']==8:return 'b8'
    if r['max_context']==8192:return '8k'
    if r['max_tokens']==16:return 'communication'
    return 'text'

def representatives(document):
    groups={}
    for r in document['records']:
        key=(r['l3']['class_id'],r['l3']['deployment_sha256'])
        groups.setdefault(key,[]).append(r)
    result=[]
    for (category,deployment),rows in groups.items():
        chosen=next((r for r in rows if r['l3']['mechanism']=='18.api_half'),rows[0])
        result.append(dict(mechanism=chosen['l3']['mechanism'],class_id=category,
            reference_deployment_sha256=deployment,profile=profile(chosen),
            covered_reference_names=[r['l3']['mechanism'] for r in rows],
            qualification_granted=False))
    return result

def scenarios():
    return [dict(name='long_prompt',tokens=4,concurrency=1,long_prompt=True),
            dict(name='generation256',tokens=256,concurrency=1,long_prompt=False),
            dict(name='concurrent2',tokens=4,concurrency=2,long_prompt=False)]

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--registry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    d=json.loads(a.registry.read_bytes());rows=representatives(d)
    a.output.write_text(json.dumps(dict(schema='dcat.night.range.plan.v1',items=rows,scenarios=scenarios(),
        registration_changed=False,qualification_granted=False),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
