"""Replay two independent TP routes against digest-checked four-stack call sites."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parent
if not sys.flags.isolated or 'PYTHONPATH' in os.environ or not (ROOT/'installed').is_dir():
    raise RuntimeError('CLEAN_INSTALL_REQUIRED')
sys.path.insert(0,str(ROOT))
import installed_tp8_21 as fixture
import torch
from collective_routes import fixture as communicator, require, BASE, NPU, MX, INT
from replica_routes import tp_routes
from test_replica_routes import capacity_case
from fault_injection.b3 import service_dispatch_ops as ops


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def one_stack(stack, evidence, sample):
    group_map=sample['tp']
    tp=tuple(tuple(group_map[str(i)]) for i in (0,1))
    cls, config, dist, direct=communicator(ROOT/'clients'/stack, evidence['files'], 'A'+stack[1])
    cases={}
    for mode in (['off','int8'] if direct and stack=='q2' else ['off']):
        reports=[]
        for e,group in enumerate(tp):
            config.enable=mode=='int8'
            config.quant_dtype=mode
            config.min_numel=128 if config.enable else None
            for rank in group:
                op=cls(group,device_group=group,unique_name=f'cpu-{stack}-{e}')
                calls=[]
                # Intentionally different local call counts. The idle replica
                # participates in a dummy only. No HCCL calls or cross-rank IO.
                for s in ([1,2] if e==0 else [3]):
                    x=torch.linspace(-4,4,steps=64*s).reshape(s,64).bfloat16()
                    dist.events=[]
                    dist.input=x
                    y=op.all_reduce(x)
                    calls.append(dict(events=dist.events,input_shape=list(x.shape),sequence=s,
                                      dummy=e==1,site='cpu.reference',alias=x.data_ptr()==y.data_ptr()))
                reports.append(dict(rank=rank,engine=e,run=sample['run'],ok=True,calls=calls))
        result=tp_routes(sample['run'],tp,reports)
        require(result['groups'][1]['business_bf16_arguments']==0,'DUMMY')
        require(result['groups'][0]['business_bf16_arguments']==(1 if config.enable else 2),'BUSINESS')
        cases[mode]=result
    return dict(image=evidence['image'],sources={k:evidence['files'][k]
                for k in ([BASE,NPU,MX,INT] if direct else [BASE,NPU])},
                int8_fixture_min_numel=128 if 'int8' in cases else None,cases=cases)


def main():
    require(Path(ops.__file__).resolve().is_relative_to(ROOT/'installed'),'SOURCE')
    meta=ROOT/'cpu-dp2-dev44.json'
    wheel,=ROOT.glob('*.whl')
    sample=json.loads(meta.read_bytes())
    require(digest(wheel)==sample['wheel'],'WHEEL')
    inputs=ROOT/'comm38-paths.json'
    known=json.loads(inputs.read_bytes())
    report={key:one_stack(key,known[key],sample['cases'][0 if key[0]=='q' else 2])
            for key in ('q2','q3','v2','v3')}
    tests=unittest.defaultTestLoader.loadTestsFromName('test_replica_routes')
    result=unittest.TextTestRunner().run(tests)
    require(result.wasSuccessful() and not result.skipped,'REGRESSION')
    payload=dict(sources={p.name:digest(p) for p in
                 [Path(ops.__file__),ROOT/'collective_routes.py',ROOT/'replica_routes.py',
                  ROOT/'test_replica_routes.py',Path(__file__),meta,inputs]},
                 wheel=digest(wheel),tests=result.testsRun,stacks=report,
                 overflow=[capacity_case('AllToAllV',reverse)[0] for reverse in (False,True)],
                 devices_used=False,real_model=False,actual_dispatch=False,real_collective=False,
                 qualification_granted=False)
    (ROOT/'replica-routes.json').write_bytes((json.dumps(payload,sort_keys=True,indent=2)+'\n').encode())
    print('TP route exercises', {k:list(v['cases']) for k,v in report.items()})


if __name__=='__main__':
    main()
