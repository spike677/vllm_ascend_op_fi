"""Rebuild one current ledger with past attempts indexed, never promoted."""
from ledger_positions import BASE, OUT, check, read, sha, pack, sys, collections, json
from dcatpfi_tools.position_history import take


def merge():
    folder=OUT/'prediction-v5-1'
    db=read(OUT/'entry-regression','capability-records')
    for old in read(folder,'capability-records')['records']:
        old['stale']=True
        if old['deployment_sha256']!=db['slots'].get(old['slot']):
            db['records'].append(old)
    current={(r['slot'],r['mechanism']):r for r in db['records'] if not r['stale']}
    assert len(current)==134
    db.update(windows={},failures=[],registry={})
    indexes=collections.Counter()
    sequence=['bare','probe','components','discovery','trialset','multisite','entry']
    for model in ('v4','v41'):
        for path in sorted(BASE.glob('dcat-blue-1214-'+model+'-*'),
                           key=lambda p:(sequence.index(p.name.split('-')[4]),int(p.name.rsplit('-r',1)[1]))):
            if not (path/'SHA256SUMS.json').exists():continue
            inp,manifest=check(path)
            db['windows'][path.name]=sha((path/'SHA256SUMS.json').read_bytes())
            if 'failure.txt' in manifest:
                db['failures'].append(dict(window=path.name,model=model,stage='发现' if not any(
                    k.endswith('-arm.json') for k in manifest) else '消费',
                    raw_text=(path/'failure.txt').read_text(errors='replace'),evidence_sha256=manifest['failure.txt']))
            codes=collections.defaultdict(set)
            for a in take(path,manifest):
                row=current[model,a['mechanism']]
                key=(model,a['mechanism'],a['site'],a['rank'])
                indexes[key]+=1
                a.update(model=model,attempt=indexes[key],retry=indexes[key]>1)
                row.setdefault('history',[]).append(a)
                if a['site']=='@registry':
                    codes[a['mechanism']].add(a['raw_text'])
                    if path.name.endswith('-r6'):
                        workers=read(path,a['mechanism']+'-challenge-arm')
                        assert all(w['image']==inp['image'] and w['opened'] is False for w in workers)
            if codes:
                assert len(codes)==40
                db['registry'][path.name]=collections.Counter(' / '.join(sorted(v)) for v in codes.values())
    for row in current.values():
        history=row.get('history',[])
        if not history:continue
        first=next((a for a in history if a['stage']),None)
        row['first_failure']=first
        # Keep historical records distinct from deployment-bound S3 validations.
        groups={}
        for a in history:
            if a['site']=='@registry':
                groups.setdefault(a['window'],[]).append(a)
        for label,workers in groups.items():
            row['attempts'].append(dict(audit_only=True,site='@registry',workers=workers,window=label,
                        passed=False,missing=[],origin='BLUE',evidence=workers[0]['evidence_sha256']))
    commands=[a for r in current.values() for a in r.get('history',[]) if 'query_sha256' in a]
    assert len(commands)==334 and not any(a['stage'] for a in commands)
    print(len(db['windows']),sum(indexes.values()),len(db['failures']))
    for k,v in db['registry'].items():print(k,v)
    (OUT/'capability-records.json').write_bytes(pack(db))
    (OUT/'registry-review.json').write_bytes(pack(db['registry']))

if __name__=='__main__':merge()
