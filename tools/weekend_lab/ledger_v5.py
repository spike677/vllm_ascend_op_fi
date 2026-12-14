"""Offline audit of a closed run. Input digests bind both live and predicted sites."""
from ledger_positions import check,read,BASE,OUT,sha,pack,sys,collections
from dcatpfi_tools.position_records import register,CapabilityRecords,identity
from dcatpfi_tools.records import selected_trial


def collect(model,rev):
    path=BASE/('dcat-blue-1214-'+model+'-'+rev)
    inputs,manifest=check(path)
    plan=read(path,'plan')
    stage=plan['stage']
    folder=OUT/('prediction-v5-'+str(stage))
    assert plan==read(folder,model) and read(path,'state')['phase']=='FINISHED'
    item=identity(inputs,read(path,'launch'),read(path,'census14-end')[0]['geometry'])
    if rev.startswith('entry-'):
        folder=OUT/'entry-regression'
        folder.mkdir(exist_ok=True)
    db=CapabilityRecords(folder/'capability-records.json',model,item)
    rows=register(db,plan,read(path,'recipes'),read(path,'census14-end'),lambda k:read(path,k),manifest,commands=rev.startswith('entry-'))
    counts=collections.Counter(r['prediction']['state'] for r in rows.values())
    assert counts==plan['counts']
    dimensions={k:collections.Counter(r[k] for r in rows.values()) for k in ('cost','verification','entry')}
    attempts=[a for r in rows.values() for a in r['attempts']]
    passed=sum(a['passed'] for a in attempts)
    failures={n:[(a['site'],[w['reason'] for w in a['workers']]) for a in r['attempts'] if not a['passed']]
              for n,r in rows.items() if r['attempts'] and not selected_trial(r)['passed']}
    report=dict(deployment=db.key,manifest=sha((path/'SHA256SUMS.json').read_bytes()),states=counts,
                dimensions=dimensions,attempts=len(attempts),passed=passed,failed=failures,qualification_granted=False)
    print(model,dimensions,len(attempts),passed,list(failures))
    (folder/(model+'-'+rev+'.json')).write_bytes(pack(report))
    lines=db.display()
    lines.insert(1,' | '.join(['---']*9))
    (folder/(model+'-'+rev+'.md')).write_bytes(('\n'.join(lines)+'\n').encode())


if __name__=='__main__':collect(*sys.argv[1:3])
