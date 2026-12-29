"""CPU-only QSA cost comparison on one installed product, using the existing fake Runner.

Run with python -I -B projection_costs.py INSTALL_ROOT [CPU_DEPENDENCIES [WINDOWS_DLLS]].
Counts Python calls during forward, not kernel work or peak allocation.
"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import patch


def count(counters, key, fn):
    def counted(*args, **kwargs):
        counters[key] += 1
        return fn(*args, **kwargs)
    return counted


def replay(detail):
    import torch
    import test_qsa_replicas
    from fault_injection.b3 import service_qsa_replicas as replica, service_qsa_production as producer

    torch.manual_seed(511)
    case=test_qsa_replicas.Replicas()
    case.setUp()
    try:
        rig,inv=case.make(0,capacity=32)
        name='b3.row9.quant_saturation'
        stamp=dict(owner='cpu',service='q',action='enable',generation=1)
        binding=replica.ProducerBinding(rig.runner,inv.targets[name],rig.ops)
        with patch.dict(os.environ,DCAT_QSA_AXIS=detail):
            before=binding.step('drained',stamp,name)
            binding.step('applied',stamp,name)
        counters=Counter()
        outputs=hashlib.sha256()
        try:
            with ExitStack() as stack:
                def track(obj,attr,key):
                    stack.enter_context(patch.object(obj,attr,count(counters,key,getattr(obj,attr))))
                for method in ('clone','cpu','item'):
                    track(torch.Tensor,method,method)
                track(producer,'local_spans','axis_calls')
                if hasattr(replica,'local_spans'):  # dev180
                    track(replica,'local_spans','axis_calls')
                hasher=SimpleNamespace(sha256=count(counters,'request_sha',hashlib.sha256))
                stack.enter_context(patch.object(replica,'hashlib',hasher))
                start=time.perf_counter()
                for step in range(257):
                    rig.shared=step%2==0
                    n=17+step%5
                    schedule=SimpleNamespace(length=n,total_num_scheduled_tokens=n,
                                             num_scheduled_tokens={'first':n-1,'second':1})
                    answer=rig.runner.execute_model(schedule)
                    outputs.update(answer.detach().contiguous().view(torch.uint8).numpy().tobytes())
                    rig.calls.clear()
                    rig.results.clear()
                    if step==127:
                        assert binding.snapshot()['events']['steps']==128
                report=binding.snapshot()
                elapsed=time.perf_counter()-start
        finally:
            stamp['action']='disable'
            binding.step('drained',stamp,name)
            released=binding.step('applied',stamp,name)
            assert released['bytes_verified'] and released['idle_audit'] and released['operands']==before['unmodified']
        axis=report['replica_axis']
        assert report['steps']==257 and report['readers']==257*len(rig.layers)*2
        assert set(report['valid_rows'].values())=={4880} and len(axis['steps'])+axis['omitted']==257
        return dict(steps=report['steps'],reads=report['readers'],axes=len(axis['steps']),omitted=axis['omitted'],
                    valid=4880,elapsed_s=round(elapsed,4),activation_result=outputs.hexdigest(),
                    reader_routes=hashlib.sha256(json.dumps(report['reader_routes'],sort_keys=True).encode()).hexdigest(),
                    calls={k:counters[k] for k in ('clone','cpu','item','axis_calls','request_sha')},clean=True)
    finally:
        case.doCleanups()


def main():
    if not sys.flags.isolated or not __debug__ or os.getenv('PYTHONPATH') or len(sys.argv) not in (2,3,4):
        raise ValueError('REQUIRE_ISOLATED_INSTALL')
    installed=Path(sys.argv[1]).resolve(strict=True)
    tests=Path(__file__).resolve().parent
    if installed==tests.parents[1]:
        raise ValueError('REQUIRE_INSTALLED_WHEEL')
    # Load only the fixture and its offline tools from the development tree.
    tools=ModuleType('tools')
    tools.__path__=[str(tests.parents[1]/'tools')]
    sys.modules['tools']=tools
    sys.path[:0]=[str(installed),*sys.argv[2:3],str(tests)]
    if len(sys.argv)==4:
        dll=os.add_dll_directory(str(Path(sys.argv[3]).resolve(strict=True)))
    from dcatpfi_tools.service_install import installed_files
    import torch
    torch.set_num_threads(1)
    results={flag or 'default':replay(flag) for flag in ('','acceptance')}
    for key in ('activation_result','reader_routes'):
        assert results['default'][key]==results['acceptance'][key]
    info=installed_files()
    assert Path(info['root'])==installed
    print(json.dumps(dict(version=info['version'],implementation=info['sha256'],torch=str(torch.__version__),
                          worker_count=1,device=False,qualification_granted=False,results=results)))


if __name__=='__main__':
    main()
