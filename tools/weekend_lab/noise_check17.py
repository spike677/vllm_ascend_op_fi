"""Exploratory check on matched, no-write controls. Never a recovery gate."""
import itertools,json,math
from v4_1214 import BASE,OUT,pack,sha

def distance(a,b):
    assert len(a)==len(b)==5 and all(math.isfinite(x) for x in [*a.values(),*b.values()])
    ranks=max(abs(x-y) for x,y in zip(sorted(a.values()),sorted(b.values())))
    return ranks,1-len(a.keys()&b.keys())/len(a.keys()|b.keys())

def maxima(pairs):
    return [max(v) for v in zip(*(distance(a,b) for a,b in pairs))]

def run():
    name='dcat-blue-1214-q4-qfollow-r3'
    p=BASE/name
    report=json.loads((OUT/(name+'-review.json')).read_bytes())
    raw=(p/'SHA256SUMS.json').read_bytes()
    assert sha(raw)==report['manifest_sha256']
    hashes=json.loads(raw)
    def read(k):
        f=k+'.json'
        b=(p/f).read_bytes()
        assert sha(b)==hashes[f]
        return json.loads(b)
    key=read('request')
    assert key['logprobs']==5 and key['temperature']==0
    def values(tag):
        reply=read(tag)
        assert reply['usage']['prompt_tokens']==71
        x,=reply['choices']
        ids=x['token_ids']
        top=x['logprobs']['top_logprobs']
        assert len(ids)==len(top)==4
        return ids,top
    bases=[values('base'+str(i)) for i in range(3)]
    assert all(t[0]==bases[0][0] for t in bases)
    positions=list(zip(*(t[1] for t in bases)))
    limits=[[1.5*v for v in maxima(itertools.combinations(s,2))] for s in positions]
    controls={}
    for i in read('qkv-site')['rows']:
        if i==6:continue   # Separate long request
        rows=read(str(i)+'-observe-close')
        assert {w['rank']:w['pid'] for w in rows}=={int(k):v for k,v in report['pids'].items()}
        assert len(rows)==2 and all(w['writes']==w['changed']==0 and w['restored'] for w in rows)
        ids,top=values(str(i)+'-observe')
        by_reference=[[distance(a,b) for a,b in zip(top,base[1])] for base in bases]
        observed=by_reference[0]
        over=[(pos,metric) for pos,(m,t) in enumerate(zip(observed,limits)) for metric,(x,y) in enumerate(zip(m,t)) if x>y]
        sensitivity=[any(x>y for pair,limit in zip(samples,limits) for x,y in zip(pair,limit)) for samples in by_reference]
        controls[i]=dict(equal_tokens=ids==bases[0][0],distances=observed,exceeded=over,by_reference=sensitivity)
    exceeded=[i for i,r in controls.items() if r['exceeded']]
    result=dict(source=name,manifest_sha256=sha(raw),request_sha256=hashes['request.json'],
        purpose='EXPLORATORY_ONLY',recovery_gate=False,full_logits_available=False,full_hidden_available=False,
        metrics=['max_rank_aligned_logprob_distance','decoded_top5_set_jaccard_distance'],
        control_count=len(controls),exceeded=exceeded,rate=len(exceeded)/len(controls),
        reference='base0',exceeded_by_reference=[[k for k,v in controls.items() if v['by_reference'][z]] for z in range(3)],
        limits=limits,controls=controls)
    (OUT/'q4-noise-check17.json').write_bytes(pack(result))
    print(len(controls),exceeded,controls[2]['distances'][0],limits[0])
if __name__=='__main__':run()
