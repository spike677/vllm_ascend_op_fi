"""Use historical, unmodified DP1 cache counts as offline DP2 counterexamples."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import tarfile
import unittest
from zipfile import ZipFile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
if not sys.flags.isolated or 'PYTHONPATH' in os.environ:
    raise RuntimeError('ISOLATION')
sys.path.insert(0,str(ROOT))
import installed_tp8_21 as reference
sys.path.insert(0,str(HERE))
from fault_injection.b3 import service_visual_cache
from dcatpfi_tools import service_transition_evidence
import test_replica_encoder as example


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def replay(model, window, records, archives):
    expected=json.loads((records/(window+'-review.json')).read_bytes())
    src=archives/('dcat-blue-1215-service-'+window)/'evidence.tar.gz'
    require(digest(src)==expected['archive'],'ARCHIVE')
    with tarfile.open(src,'r:gz') as archive:
        raw=archive.extractfile('device/discovery-final.json').read()
    discovery=json.loads(raw)
    counts=[s['encoder'] for s in discovery['status']]
    require(counts==expected['image_discovery']['encoder_end'] and discovery['members']==[0,1]
            and discovery['bindings'] is False and discovery['plugin'] is False,'REFERENCE')
    cases=[]
    for rank,cache in enumerate(counts):
        require(sum(cache['caches'].values())>0,'NOT_A_STALE_COUNTEREXAMPLE')
        for prefix in (True,False):
            for i in (0,1):
                args=example.visual_sample(model,prefix=prefix)
                example.check(model,args)
                row,= [e for e in args[3]['applied'] if e['engine']==i]
                row['workers'][0]['encoder']=cache
                try:
                    example.check(model,args)
                except ValueError as error:
                    require(str(error)=='PATCH_CACHE_WORKER_STALE','REJECTION')
                    cases.append(dict(simulated_engine=i,source_rank=rank,prefix=prefix,
                                      rejection=str(error)))
                else:
                    raise RuntimeError('STALE_CACHE_ACCEPTED')
    return dict(window=window,archive=digest(src),raw=sha256(raw).hexdigest(),
                unmodified_dp1_counts=counts,counterexamples=cases)


def main(records,archives):
    wheel,=ROOT.glob('*.whl')
    require(digest(wheel)==json.loads((records/'build-dev45.json').read_bytes())['sha256'],'WHEEL')
    sources={p.name:digest(p) for p in HERE.glob('*.py')}
    with ZipFile(wheel) as dist:
        for m in (service_visual_cache,service_transition_evidence):
            p=Path(m.__file__).resolve()
            name=p.relative_to(reference.INSTALL.resolve()).as_posix()
            require(dist.read(name)==p.read_bytes(),'INSTALLED_SOURCE')
            sources[name]=digest(p)
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_replica_cycle','test_replica_encoder'])
    result=unittest.TextTestRunner().run(suite)
    require(result.wasSuccessful() and not result.skipped,'TESTS')
    models={k:replay(k,w,records,archives) for k,w in [('q4','qvis43'),('v41','vvis43')]}
    out=dict(wheel=digest(wheel),sources=sources,models=models,installed_tests=result.testsRun,
             scope='Only original DP1 cache count fields overlaid on synthesized CPU traces.',
             control_started=False,devices_used=False,real_dp2=False,qualification_granted=False)
    (HERE/'encoder.json').write_bytes((json.dumps(out,sort_keys=True,indent=2)+'\n').encode())
    print({k:len(v['counterexamples']) for k,v in models.items()})


if __name__=='__main__':
    main(*(Path(s).resolve() for s in sys.argv[1:]))
