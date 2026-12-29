"""Check variant filtering only. Supply real archived DP1 site facts to the DP2 branch.

Uses no live model, site discovery, service, device or trial. Run from outside the
repository, pointing at an isolated installation and the service20 evidence.
"""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
from unittest.mock import patch
from zipfile import ZipFile


def check(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(base, docs, root, output):
    check(sys.flags.isolated and 'PYTHONPATH' not in os.environ and not output.exists(), 'ISOLATION')
    sys.path.insert(0,str(base))
    import installed_tp8_21 as fixture
    from fault_injection.b3 import service_worker as sw
    from fault_injection.b3.service_catalogue import PATCH_NAMES, PATCH_PRECISION, PATCH_PADDING

    wheel,=base.glob('*.whl')
    path=Path(sw.__file__).resolve()
    member=path.relative_to(fixture.INSTALL.resolve()).as_posix()
    with ZipFile(wheel) as z:
        check(z.read(member)==path.read_bytes(),'WORKER_SOURCE')
    results={}
    for model,window in [('q4','qvis43'),('v41','vvis43')]:
        report=json.loads((docs/(window+'-review.json')).read_bytes())
        src=root/('dcat-blue-1215-service-'+window)/'evidence.tar.gz'
        check(digest(src)==report['archive'],'ARCHIVE')
        observed=[]
        with tarfile.open(src,'r:gz') as tf:
            for part in ('startup','final'):
                raw=tf.extractfile('device/discovery-'+part+'.json').read()
                doc=json.loads(raw)
                check(doc['members']==[0,1] and doc['plugin'] is False and doc['bindings'] is False,
                      'READ_ONLY_ARCHIVE')
                for worker in doc['sites']:
                    sites=worker['sites']
                    check(set(sites)==set(PATCH_NAMES),'VARIANTS')
                    facts={n:{k:v for k,v in x.items() if k!='reason'} for n,x in sites.items()}
                    check(all(x==facts[PATCH_NAMES[0]] for x in facts.values()),'ROLE_DRIFT')
                    profile=sw.PROFILES[model]
                    record=facts[PATCH_NAMES[0]]
                    check(record['dispatch']['model']==model and 'permit' not in record,'MODEL')
                    # Only the local role is supplied. No attempt to fake a DP2 topology.
                    identity={'replica':{'simulated':True},'runtime':{'dp':2}}
                    with patch.object(sw,'candidate',return_value=(record,None,object())) as mock, \
                         patch.object(sw,'permit',side_effect=AssertionError('TRIAL')):
                        found=sw.resolve_sites(None,profile,PATCH_NAMES,identity,{})
                        check(mock.call_count==1,'DISPATCH')
                    check(all('permit' not in x for x in found.values()),'NO_AUTHORITY')
                    mismatches=[]
                    for name in PATCH_NAMES:
                        supported=(model=='q4' or name not in (PATCH_PRECISION,PATCH_PADDING))
                        reason='SERVICE_READ_ONLY' if supported else 'PATCH_CONV_REQUIRED'
                        check(sites[name]['reason'].endswith(reason),'ARCHIVED_REASON')
                        actual=found[name]
                        if (actual.get('candidate_only',False) is not supported or
                             (supported and actual.get('reason')!='DP2_READ_ONLY') or
                             (not supported and not actual.get('reason','').endswith(reason))):
                            mismatches.append(name)
                    observed.append(dict(part=part,rank=worker['rank'],raw=sha256(raw).hexdigest(),
                                         operation=record['dispatch']['operation'],mismatches=mismatches,
                                         reasons={k:v['reason'] for k,v in found.items()}))
        check(len(observed)==4,'RANKS')
        results[model]=dict(window=window,archive=report['archive'],observed=observed)
    out=dict(wheel=digest(wheel),worker=digest(path),fixture=digest(Path(__file__)),models=results,
             scope='DP1 archived site facts. Only the DP2 local variant filter is exercised.',
             devices_used=False,real_dp2=False,trial=False,qualification_granted=False)
    output.write_bytes((json.dumps(out,sort_keys=True,indent=2)+'\n').encode())
    print({k:sum(len(x['mismatches']) for x in v['observed']) for k,v in results.items()})


if __name__=='__main__':
    replay(*(Path(p).resolve() for p in sys.argv[1:]))
