"""Replay pre-arm binding metadata only. Outcomes are opened after prediction freeze."""
from v4_1214 import OUT,BASE,P,sha,pack,D
from match_positions import evaluate,generic,component
import json,collections
from pathlib import Path

RUNS={'qwen2-026':['t2','t1-native','cross'],'qwen3-026':['v5','v5-native','activation-r2'],
      'glm-026':['t1','t2'],'glm-qwen4':['t2','t3','join'],
      'v2lite-026':['t1'],'v2lite-qwen4':['t1','t3','join']}
def load(p):return json.loads(p.read_bytes())
def predict(row,boots):
    n=row['internal_name']
    role=row['role']
    targets=[{t['name']:t for t in b.get(n,{}).get('targets',[]) if t.get('name')} for b in boots]
    common=set.intersection(*(set(t) for t in targets))
    generic_key=n.startswith('generic.')
    if n.startswith('generic.weight.'):
        # Search across parameterized modules, not only the INT8 output projection.
        targets=[{t['name']:t for b in boot.values() for t in b.get('targets',[])
                  if t.get('name') and t.get('weight_dtype')} for boot in boots]
        common=set.intersection(*(set(t) for t in targets))
    sites=[]
    for site in sorted(common):
        if generic_key:
            layout=None
            if n.startswith('generic.weight.'):
                layout=all(t[site]['weight_dtype'] in ('torch.bfloat16','torch.float16','torch.float32') or
                           (t[site]['weight_dtype']=='torch.int8' and not n.endswith('.precision')) for t in targets)
            sites.append(generic(site,None,layout,None))
        else:
            sites.append(component(site,True))
    if not sites:
        evidence=row.get('conditions',{}).get('component_protocol',{}).get('state')
        # A missing model review is not evidence of incompatibility.
        absent=evidence in ('INCOMPATIBLE','ABSENT','ADAPTER_MISSING')
        if 'reason' in row and row['reason'].startswith(('No patch tower','Tied input embedding','BF16 projections lack',
                    'Standalone rotary call','Native destination/residual','No W8A8 QMM')):
            absent=True
        if generic_key:
            sites.append(generic(role,None,None,False if absent and n.startswith('generic.kv.') else None))
        else:sites.append(component(role,False if absent else None))
    return evaluate(sites)

def run(name,suffixes):
    cfg={'qwen2-026':P/'holdout-qwen2-026-v4.json','qwen3-026':P/'holdout-qwen3-026-v5.json'}.get(
         name,P.parent/('composition-predictions-v3-20261212/'+name+'.json'))
    prior=load(cfg)
    labels=[name+'-1212-'+s for s in suffixes]
    raw=BASE/('dcat-blue-'+labels[0])
    file=raw/'bootstrap.json'
    assert sha(file.read_bytes())==load(raw/'SHA256SUMS.json')[file.name]
    ranks=load(file)['ranks']
    assert sorted(r['rank'] for r in ranks)==[0,1]
    boots=[r['value']['recipes'] for r in ranks]
    rows={r['internal_name']:predict(r,boots) for r in prior['rows']}
    assert len(rows)==67
    prediction=dict(model=name,protocol='pre-arm binding replay; no trial results as features',
        matcher=sha((D/'match_positions.py').read_bytes()),compiler=sha(Path(__file__).read_bytes()),
        boot=sha(file.read_bytes()),prior=sha(cfg.read_bytes()),rows=rows,qualification_granted=False)
    frozen=OUT/('replay-'+name+'.json')
    assert not frozen.exists() or frozen.read_bytes()==pack(prediction)
    frozen.write_bytes(pack(prediction))
    attempts=collections.defaultdict(list)
    for label in labels:
        review=load(P/(label+'-review.json'))
        assert review['forecast_sha']==prediction['prior']
        assert review['original_manifest']==sha((BASE/('dcat-blue-'+label)/'SHA256SUMS.json').read_bytes())
        for r in review['rows']:
            if r['outcome'] in ('FAILED','REFUSED_BEFORE_ARM','PASSED'):
                attempts[r['internal_name']].append([label,r['outcome'],r['receipt_sha256']])
    previous={r['internal_name']:r['state']=='EXPECTED_OPEN' for r in prior['rows']}
    def scores(idx):
        counts=dict(n=len(attempts),unobserved=67-len(attempts),old_fp=0,old_fn=0,trial_fp=0,trial_fn=0,unknown_observed=0)
        for k,a in attempts.items():
            passed=a[idx][1]=='PASSED'
            for tag,v in [('old',previous[k]),('trial',rows[k]['candidate'])]:
                if v!=passed:counts[tag+('_fp' if v else '_fn')]+=1
            counts['unknown_observed']+=int(rows[k]['state']=='UNKNOWN')
        return counts
    return dict(name=name,frozen=sha(frozen.read_bytes()),states=collections.Counter(v['state'] for v in rows.values()),
                first=scores(0),latest=scores(-1),attempts=attempts)
if __name__=='__main__':
    results=[run(k,v) for k,v in RUNS.items()]
    for r in results:print(r['name'],r['states'],r['latest'])
    (OUT/'replay-comparison.json').write_bytes(pack(results))
