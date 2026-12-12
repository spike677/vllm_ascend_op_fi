"""Merge evidence by immutable image and model, preserving the source status vocabulary."""
import hashlib
import json
from collections import Counter
from pathlib import Path

P=Path(__file__).resolve().parents[2]/'docs/v1.1-20261206/entry-audit-20261207/weekend-20261211'
OLD=P.parent/'plan-v1.4-proposal-20261211'
V3=P.parent/'composition-predictions-v3-20261212'
STATES=('EXPECTED_OPEN','EXPECTED_CLOSED','DYNAMIC_BRANCH')
OUTCOMES=('PASSED','FAILED','REFUSED_BEFORE_ARM','UNRESOLVED','NOT_OBSERVED')


def one(folder,pattern):
    f,=folder.glob(pattern)
    return f


def read(path):
    return json.loads(path.read_bytes())


def ref(path):
    return dict(path=path.relative_to(P.parent).as_posix(),sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def image(prefix,folder=P,extra=None):
    src=one(folder,prefix+('-r4-pc.json' if '7265' in prefix else '*-pc.json'))
    s=read(src)
    assert s['status']=='PC_SHA_VERIFIED'
    check=one(folder,prefix+('*checks-r1.json' if folder==OLD and '7265' in prefix else '*s1*2-r1.json'))
    d=read(check)
    assert all(s[k]==d[k] for k in ('image_id','repo_digest'))
    assert not d['devices_used']
    refs=[ref(src),ref(check)]
    libraries={'postwrite':d['s2']['status']}
    if extra:
        more=read(P/extra)
        assert more['image_id']==s['image_id'] and more['pc_verified']
        refs.append(ref(P/extra))
        libraries.update({k:more['status'] for k in more['artifacts']})
    cleanup=list(folder.glob(prefix+'*cleanup.json'))
    frees=[]
    for f in cleanup:
        c=read(f)
        if c.get('free_after'):
            frees.append(dict(source=ref(f),bytes=c['free_after']))
    return dict(image_id=s['image_id'],digest=s['repo_digest'],S0=s['files'],
                S1={k:v['status'] for k,v in d['s1'].items()},S2=libraries,proofs=refs,
                free_after_cleanup=frees or None,disk_gap=None if frees else 'No image-specific cleanup reading')


def grouped(img,platform,model,forecast=None,observed=None,gap=None):
    row=dict(**img,platform=platform,model=model,forecast=None,S3=None,gap=gap)
    if forecast:
        f=read(forecast)
        if str(f['image']).startswith('sha256:'):assert f['image']==img['image_id']
        names={r['internal_name']:r['state'] for r in f['rows']}
        assert len(names)==len(f['rows'])==67
        counts=Counter(names.values())
        assert counts==f['counts'] and not set(counts)-set(STATES)
        row['forecast']=dict(proof=ref(forecast),states={k:counts[k] for k in STATES},
                             unique_public=len({r['public_name'] for r in f['rows']}))
    else:row['forecast_gap']='No independent frozen 67-row forecast for this tuple'
    if observed:
        d=read(observed)
        record=dict(proof=ref(observed))
        if 'first_attempt' in d:
            rows=d['rows'] if 'rows' in d else d['first_attempt']['rows']
            assert {r['internal_name']:r['prediction'] for r in rows}==names and len(rows)==len(names)
            record.update(first={})
            for pred in STATES:
                c=Counter(r['outcome'] for r in rows if r['prediction']==pred)
                assert not set(c)-set(OUTCOMES)
                record['first'][pred]={k:c[k] for k in OUTCOMES}
        else:
            record['representative']=d['decision']
        row['S3']=record
    return row


def main():
    rows=[]
    old=image('v0.26.0rc1-7265a3a08bba',OLD)
    native=P/'cann93-s2.json'
    n=read(native)
    new=dict(image_id=n['image_id'],digest=None,S0=None,S1=None,
             S2={k:n['status'] for k in n['artifacts']},proofs=[ref(native)],free_after_cleanup=None,
             disk_gap='Existing image retained',identity_gap='Local image ID; no matched registry manifest in this batch')
    for model in ('glm','v2lite'):
        for stack,img in [('026',old),('qwen4',new)]:
            k=model+'-'+stack
            rows.append(grouped(img,'A2',model,V3/(k+'.json'),P/(k+'-v3-score.json'),'First attempts only; per-role follow-ups separate'))
    first=P/'weekend-independent-live.json'
    q2=grouped(old,'A2','Qwen2.5-7B',P/'holdout-qwen2-026-v4.json',gap='Only role trials')
    q2['S3']=dict(proof=ref(first),first=read(first)['qwen2-026']['assessment']['matrix'])
    rows.append(q2)
    q3=P/'prospective-v4-v5.json'
    rows.append(grouped(old,'A2','Qwen3-0.6B',P/'holdout-qwen3-026-v5.json',q3 if q3.exists() else None,'Only role trials' if q3.exists() else 'Review incomplete'))
    q4=grouped(new,'A2','Qwen4',gap='Single-request engineering reset; no causal text change established')
    q4['S3']={}
    for suffix in ('gdn-r2','qsa-r1'):
        f=P/('q4-1212-product-'+suffix+'-review.json')
        q4['S3'][suffix]=dict(proof=ref(f),controller=read(f)['controller_phase'],
                              counts=Counter(v['status'] for v in read(f)['rows'].values()))
    rows.append(q4)
    for acronym,code in [('v1a','v0.30.0-61584d790fa3'),('v1b','v0.32.0rc1-2bb711fb505c')]:
        rows.append(grouped(image(code),'A2','Qwen2.5-7B',observed=P/(acronym+'-qwen25-r2-review.json'),gap='V1 TP2 representative only'))
    for variant,code in [('v4','v0.30.0-a3-fae1284bda31'),('v41','v0.32.0rc1-a3-ceeb43a7cc17')]:
        pred=P/('official-'+variant+'-forecast-r1.json')
        rows.append(grouped(image(code,extra='cann921-s2.json' if variant=='v41' else None),
                            'A3',read(pred)['model'],pred,gap='Missing .87 bare service and eight-worker runtime evidence'))
    for chip,key,folder in [('A2','947ea1f45331',OLD),('A3','a7ab08f1f7e8',P),('A5','a163eeea83b5',P)]:
        if not list(folder.glob('*'+key+'*s1*2-r1.json')):continue
        rows.append(grouped(image('*'+key,folder,'cann921-a5-s2.json' if chip=='A5' and (P/'cann921-a5-s2.json').exists() else None),chip,None,gap='Stack check only; no model assigned'))
    assert len({(r['image_id'],r['platform'],r['model']) for r in rows})==len(rows)
    out=dict(scope='Development snapshots. Three frozen prediction labels and five observation outcomes retained separately.',
             qualification_granted=False,rows=rows)
    (P/'deployment-evidence-20261212.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
    print(len(rows),'distinct tuples')


if __name__=='__main__':main()
