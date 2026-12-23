"""Separate native observability, inner decision input and cleanup."""
import json
from collections import Counter
from hashlib import sha256
from .effect_live_review import receipts


def assess(raw):
    reviewed=json.loads((raw/'verified.json').read_bytes())
    assert reviewed['archive_sha256']==sha256((raw/'evidence.tar.gz').read_bytes()).hexdigest()
    assert all(reviewed['release'].values())
    device=raw/'captured/device'
    logs=list(receipts((device/'server.log').read_text(encoding='utf8',errors='replace').splitlines()))
    runtime=json.loads((device/'identity.json').read_bytes())
    results=[]
    for run in reviewed['runs']:
        assert run['name']=='effect.nan' and run['score_cap'] is None and run['level']=='high'
        item=run['controlled']
        assert item['all_hooks_removed'] and set(item['workers'])=={0,1}
        for rank in item['workers']:
            events=[]
            for key in run['receipts']:
                row,=[r for r in logs if r['receipt']==key and r['rank']==rank]
                assert row['boot']==reviewed['boot'][str(rank)] and row['generation']==run['generation']
                assert row['ok'] and not row['sampling_error']
                events.append(row)
            assert all(not e['attached'] and e['pending']==0 for e in events[3:])
            assert events[2]['counters']==events[3]['counters']==events[4]['counters']==events[5]['counters']
            for i,mode in enumerate(('greedy','random'),1):
                c=Counter(events[i]['counters'])
                c.subtract(events[i-1]['counters'])
                assert min(c.values())>=0 and c['changed']==run[mode]['changed_by_engine'][str(rank)]>0
                expected=c['original_nan']+c['changed_scores']
                def stage(name):
                    if c[name+'_mismatch']:
                        return 'mismatch'
                    if name=='native' and c['statistics_disabled']:
                        return 'disabled' if c['statistics_disabled']==c['calls'] else 'mixed'
                    if c[name+'_absent'] or c[name+'_unavailable']:
                        return 'not_observed'
                    return ('observed' if c['calls']==c[name+'_verified']>0 and c[name+'_nans']==expected
                            else 'incomplete')
                results.append(dict(client=run['client'],engine=rank,mode=mode,counts=dict(c),
                                    decision=stage('decision'),native=stage('native'),stopped=True))
    return dict(runtime={k:runtime.get(k) for k in ('native_nan','raises')},
                evidence=reviewed['archive_sha256'],paths=results,
                observations=dict(native=Counter(r['native'] for r in results),
                                   decision=Counter(r['decision'] for r in results)),
                totals=dict(sum((Counter(r['counts']) for r in results),Counter())))
