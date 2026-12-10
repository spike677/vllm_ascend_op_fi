"""Verify retained failed-window originals and numerical comparisons, without PASS."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def review(root):
    source=Path(__file__).resolve().parents[1]/'experiments/v2_readonly_20261209/review_window.py'
    spec=importlib.util.spec_from_file_location('base_readonly_review',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.review(root)
    assert result['status']=='FAILED'
    result['comparisons']=[]
    for left,right in (('pass1','pass2'),('pass2','pass3')):
        if not (root/(right+'-15-response.json')).exists():continue
        differences=[];answer_differences=[];calls=0;different_calls=0
        for i in range(16):
            labels=[f'{p}-{i:02d}' for p in (left,right)]
            responses=[json.loads((root/(label+'-response.json')).read_bytes()) for label in labels]
            if responses[0]['choices']!=responses[1]['choices']:answer_differences.append(i)
            any_difference=False
            for rank in (0,1):
                folders=[root/'logits'/label/('rank'+str(rank)) for label in labels]
                records=[json.loads((folder/'manifest.json').read_bytes()) for folder in folders]
                assert all(r['removed'] and not r['errors'] for r in records)
                if len(records[0]['events'])!=len(records[1]['events']):any_difference=True
                for a,b in zip(records[0]['events'],records[1]['events']):
                    raw=[(folder/row['file']).read_bytes() for folder,row in zip(folders,(a,b))]
                    assert all(hashlib.sha256(data).hexdigest()==row['sha256'] for data,row in zip(raw,(a,b)))
                    equal=raw[0]==raw[1] and a['shape']==b['shape'] and a['dtype']==b['dtype']
                    calls+=1;different_calls+=not equal;any_difference|=not equal
            if any_difference:differences.append(i)
        result['comparisons'].append(dict(pair=[left,right],logits_different_requests=differences,
            answer_different_requests=answer_differences,compared_rank_calls=calls,different_rank_calls=different_calls))
    result.update(injection_executed=False,capture_started=(root/'capture-start.json').exists(),
        first_error_sha256=hashlib.sha256((root/'first-error.txt').read_bytes()).hexdigest(),
        isolation_restoration=json.loads((root/'isolation-restoration.json').read_bytes()))
    return result


if __name__=='__main__':
    result=review(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(result,ensure_ascii=False))
