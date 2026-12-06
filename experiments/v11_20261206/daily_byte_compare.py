"""Compare observed daily outputs across candidates, without qualification transfer."""
import hashlib,json,pathlib,sys


def require(ok,reason):
    if not ok:raise ValueError('DAILY_COMPARISON_'+reason)


def read(path):
    return json.loads(path.read_bytes())


def hashes(row,members):
    values=row.get('hashes',[]);ranks=[v.get('rank') for v in values]
    require(len(ranks)==len(members) and set(ranks)==set(members),'RANK_SET')
    result={}
    for value in values:
        steps=value.get('steps')
        require(isinstance(steps,list) and bool(steps),'EMPTY_LOGITS')
        require(all(isinstance(s,str) and len(s)==64 and all(c in '0123456789abcdef' for c in s) for s in steps),'LOGITS_SHA')
        result[value['rank']]=steps
    return result


def compare_summaries(left,right,members):
    require(isinstance(left,list) and isinstance(right,list) and len(left)==len(right) and len(left)>0,'CASE_SET')
    checks=[]
    for index,(a,b) in enumerate(zip(left,right)):
        for field in ('choice_index','batch_max_tokens'):
            require(a.get(field)==b.get(field),'BATCH_CHOICE_ORDER')
        ah,bh=hashes(a,members),hashes(b,members)
        checks.append(dict(case=index,full_logits_bitwise_equal=ah==bh,
                           choices_equal=a.get('choices')==b.get('choices'),
                           nonfinite_equal=a.get('nonfinite')==b.get('nonfinite')))
    return checks


def requests(stage):
    result={};counts={4:0,8:0}
    for p in sorted(stage.glob('*.request.json')):
        data=read(p);data.pop('request_id',None)
        tokens=data.get('max_tokens');require(tokens in counts,'REQUEST_TOKEN_RANGE')
        prompts=data.get('prompt');counts[tokens]+=len(prompts) if isinstance(prompts,list) else 1
        require(p.name not in result,'DUPLICATE_REQUEST')
        result[p.name]=data
    require(bool(result),'REQUESTS_MISSING')
    require(counts=={4:8,8:8},'FULL_REQUEST_SUITE')
    return result


def compare_items(left,right,*,left_sha,right_sha,members=(0,1)):
    left,right=pathlib.Path(left),pathlib.Path(right)
    for p,sha in ((left,left_sha),(right,right_sha)):
        review=read(p/'review.json')
        require(review.get('status')=='PASSED' and review.get('mode')=='daily','DAILY_REVIEW_REQUIRED')
        require(review.get('source_manifest_sha256')==sha,'CANDIDATE_IDENTITY')
    stages={}
    for stage in ('baseline','fault','restored'):
        a,b=left/stage,right/stage
        require(requests(a)==requests(b),'REQUEST_INPUT_DRIFT:'+stage)
        old,new=read(a/'summary.json'),read(b/'summary.json')
        require(len(old)==len(new)==16,'FULL_EIGHT_QUESTIONS_FOUR_AND_EIGHT_TOKENS')
        stages[stage]=compare_summaries(old,new,members)
    passed=all(all(v for k,v in row.items() if k!='case') for rows in stages.values() for row in rows)
    originals={}
    for side,root in (('c22',left),('c23',right)):
        originals[side]={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in sorted(root.rglob('*.json')) if p.is_file()}
    return dict(status='BITWISE_EQUAL' if passed else 'DIFFERENT',stages=stages,
                left_source_manifest_sha256=left_sha,right_source_manifest_sha256=right_sha,
                originals=originals,qualification_migrated=False)


if __name__=='__main__':
    report=compare_items(sys.argv[1],sys.argv[2],left_sha=sys.argv[3],right_sha=sys.argv[4])
    pathlib.Path(sys.argv[5]).write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='originals'}))
    raise SystemExit(report['status']!='BITWISE_EQUAL')
