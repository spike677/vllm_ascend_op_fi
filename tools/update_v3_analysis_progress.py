"""Summarize completed per-image source reviews; never manufacture a prediction."""
import hashlib
import json
from datetime import datetime,timezone
from build_glm_kv_review_v3 import OUT


def main():
    names={c['id'] for c in json.loads((OUT/'boundary-contracts-v3.json').read_bytes())['contracts']}
    groups=('negative','norm','mlp','activation','kv','head','attention','sampling','native-kv','last-projection')
    images={i:dict(total_variants=len(names),compiled_by_group={},pending_analysis=[]) for i in ('026','qwen4')}
    inputs={};seen={i:set() for i in images}
    for group in groups:
        path=OUT/('glm-'+group+'-semantic-review-v3.json')
        if not path.exists():continue
        inputs[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
        for packet in json.loads(path.read_bytes())['results']:
            image,name=packet['image'],packet['internal_name']
            assert name in names and name not in seen[image],(image,name,'UNKNOWN_OR_DUPLICATE_REVIEW')
            seen[image].add(name)
            images[image]['compiled_by_group'].setdefault(group,[]).append(name)
    for image,row in images.items():
        row['pending_analysis']=sorted(names-seen[image]);row['compiled_variants']=len(seen[image])
        for values in row['compiled_by_group'].values():values.sort()
    value=dict(status='INCOMPLETE_NOT_FROZEN' if any(r['pending_analysis'] for r in images.values()) else 'SOURCE_REVIEW_COMPLETE_NOT_FROZEN',
        updated_at=datetime.now(timezone.utc).isoformat(),models={'GLM-4-9B-0414':{'images':images}},input_sha256=inputs,
        incomplete_is_not_unknown_or_closed=True,qualification_granted=False)
    (OUT/'glm-v3-analysis-progress.json').write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({i:{k:v for k,v in r.items() if k!='compiled_by_group'} for i,r in images.items()}))


if __name__=='__main__':main()
