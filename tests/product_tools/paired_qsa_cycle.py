"""Isolated dcat and registry lifecycle with two CPU engines and scheduled request fixtures.

Run under python -I -B with the installed directory and optional CPU
dependencies and DLL directory, from outside the checkout. No NPU, vLLM
scheduler, live traffic, real ELF or cross-process transport is exercised.
"""
import asyncio
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as NS
from unittest.mock import patch

import sys
from types import ModuleType


def activate_fixture():
    if not sys.flags.isolated or not __debug__ or os.getenv('PYTHONPATH') or len(sys.argv) not in (2,3,4):
        raise ValueError('REQUIRE_ISOLATED_INSTALL')
    installed=Path(sys.argv[1]).resolve(strict=True)
    tests=Path(__file__).resolve().parent
    if installed==tests.parents[1]:
        raise ValueError('REQUIRE_INSTALLED_WHEEL')
    tools=ModuleType('tools')
    tools.__path__=[str(tests.parents[1]/'tools')]
    sys.modules['tools']=tools
    sys.path[:0]=[str(installed),*sys.argv[2:3],str(tests),
                  str(tests.parents[1]/'tools/service_validation'),str(tests.parent/'worker_extension')]
    return os.add_dll_directory(str(Path(sys.argv[3]).resolve(strict=True))) if len(sys.argv)==4 else None


if __name__=='__main__':
    dll=activate_fixture()


import torch

from dcatpfi_tools import service_dedicated as controller, service_socket
from dcatpfi_tools import service_dedicated_worker as extension
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_install import installed_files
from dcatpfi_tools.service_replicas import ReplicaDiscovery, merge_views
from fault_injection.b3.service_snapshot_ownership import Owners
from test_dedicated_qsa_tp import Pair, FourWorkers, through_wire, in_process
from test_paired_commands import bound, call, environment
from test_qsa_replicas import Replicas
from test_snapshot_ownership import group


def cycle(family,detail,steps):
    role='q4-dp-queries'
    env=environment(role)
    info=installed_files()
    with ExitStack() as stack:
        loop=stack.enter_context(asyncio.Runner())
        root=Path(stack.enter_context(TemporaryDirectory())).resolve()
        grant=root/'permit.json'
        env.update(DCAT_B3_OPERATIONS=str(root/'ops'),DCAT_SERVICE_TRIAL_FILE=str(grant),
                   DCAT_QSA_AXIS='acceptance' if detail else '')
        rig=Replicas()
        rig.setUp()
        stack.callback(rig.doCleanups)
        stack.enter_context(patch.dict(os.environ,env))
        record,=[x for x in bound(role) if x['public']=='quant.saturation']
        name=record['internal']
        run=env['DCAT_DISCOVERY_RUN_ID']
        rig.owners=replace(Owners.bind(*group(2)),service=run)
        sim=Pair(rig,None,None,variable=True)
        stack.enter_context(patch.object(extension,'environment',return_value=root))
        stack.enter_context(patch.object(controller,'lease',in_process))
        stack.enter_context(patch.object(torch,'npu',NS(synchronize=lambda:None),create=True))
        stack.enter_context(patch('fault_injection.b3.service_worker.software',return_value={'sha256':'test'}))
        discovery=ReplicaDiscovery(sim,sim.args)
        loop.run(discovery.start())
        view=through_wire(loop.run(snapshot(discovery,[name],phase='startup')))
        gate=NS(root=root,local=discovery,index=0,confirm=sim.confirm,inflight=0,completed=0,quarantined=False)
        gate.abort=lambda _:setattr(gate,'quarantined',True)
        controller.save(root/'open',dict(run=run))
        control=controller.PairedControl(gate,merge_views([view]))
        assert control.owners==rig.owners
        targets={str(r['rank']):r['sites'][name]['witness'] for r in view['sites']}
        grant.write_text(json.dumps(dict(scope='isolated-development',boots=discovery.boots,
                                          expires=int(time.time())+180,targets={name:targets})),encoding='utf8')
        grant.chmod(0o400)
        stack.callback(lambda: grant.chmod(0o600) if grant.exists() else None)
        received=[]
        def send(op,payload):
            received.append(op)
            return through_wire(loop.run(control.command(op,payload)))
        stack.enter_context(patch.object(service_socket,'call',send))
        def cmd(op):
            result=call(record[family][op])
            assert result['exit_code']==0,(op,str(result)[:500])
            return result
        active=cmd('enable')['active_key']
        assert active['name']==name and active['key'][0]==run
        points=[]
        forwards=[0]*len(rig.owners.tp)
        tokens=[0]*len(forwards)
        waves=[((3,),()),((),(1,4)),((1,)*4,(2,)*4),((2049,),()),((),(4096,)),((8192,),())]
        for i in range(steps):
            wave=waves[i] if i<len(waves) else waves[i%3]
            for engine,counts in enumerate(wave):
                forwards[engine]+=bool(counts)
                tokens[engine]+=sum(counts)
            for w in sim.workers.values():
                runner=w.model_runner
                engine=w._dcat_service_identity['replica']['engine']
                counts=wave[engine]
                ids=[f'{engine}-{i}-{j}' for j in range(len(counts))]
                runner.req_states.req_id_to_index=dict(zip(ids,range(32-len(ids),32),strict=True))
                runner.execute_model(NS(length=sum(counts),num_scheduled_tokens=dict(zip(ids,counts,strict=True)),
                                        total_num_scheduled_tokens=sum(counts)),None,not counts)
            sim.delivered+=sum(map(len,wave))
            control.gate.completed=sim.delivered
            if i in {0,1,2,3,4,5,128,256,steps-1}:
                offset=len(received)
                status=cmd('status')
                assert received[offset:]==['status'] and status['active_key']==active
                reports=[item['value']['report'] for item in status['ranks']]
                assert [item['rank'] for item in status['ranks']]==list(rig.owners.members)
                actual=[]
                for report,rank in zip(reports,rig.owners.members,strict=True):
                    axis=report['replica_axis']
                    e=axis['engine']
                    assert rank in rig.owners.tp[e] and report['steps']==forwards[e]
                    assert axis['dummy']==i+1-forwards[e] and axis['no_forward']==0
                    assert len(axis['steps'])==min(forwards[e],96 if detail else 2)
                    assert axis['omitted']+len(axis['steps'])==forwards[e]
                    assert all(('requests' in s)==detail for s in axis['steps'])
                    readers=report['valid_rows']
                    if forwards[e]:
                        assert set(readers.values())=={tokens[e]} and len(readers)>0
                        for suffix in ('.qkv_proj','.indexer.index_qk_proj'):
                            assert sum(k.endswith(suffix) for k in readers)*2==len(readers)
                    assert not report['first_failure'] and not report['recovery_required']
                    a=report['attempts']
                    assert a['hits']==a['consumed']==report['readers']==forwards[e]*len(readers)
                    assert a['failed']==report['rejected']==0
                    actual.append((rank,report['readers'],axis['omitted']))
                points.append(dict(step=i+1,scheduled=list(map(len,wave)),positions=list(tokens),
                                   forwards=list(forwards),readers=actual))
        closed=cmd('disable')
        assert closed['recovery_proven'] and closed['outcome']=='applied'
        assert received[-2:]==['status','clean'] and sim.log.count('reset_prefix_cache')==2
        assert sim.log.count('resume_scheduler')==2 and not sim.paused
        assert not closed['qualification_granted']
        assert control.current is None and not gate.quarantined
        for w in sim.workers.values():
            assert w._dcat_binding.audit()['bytes_verified']
        return dict(points=points,installed=info['sha256'],commands=received,
                    family=family,detail=detail,cpu_fixture=True,qualified=False,
                    bytes_verified=True,cache_resets=2,active_key_cleared=True)


def main():
    torch.set_num_threads(1)
    here=Path(sys.argv[1]).resolve(strict=True)
    assert Path(installed_files()['root'])==here
    cases=[cycle(family,detail,399) for family in ('dcat','registry') for detail in (False,True)]
    for name,module in list(sys.modules.items()):
        if name.split('.')[0] in ('dcatpfi_tools','fault_injection') and getattr(module,'__file__',None):
            assert Path(module.__file__).resolve(strict=True).is_relative_to(here),name
    def numeric(case):
        return [(p['step'],p['scheduled'],p['positions'],p['forwards'],
                 [x[:2] for x in p['readers']]) for p in case['points']]
    baseline=numeric(cases[0])
    for case in cases:
        assert numeric(case)==baseline and min(baseline[-1][3])>256
        assert min(baseline[-1][2])>4096 and all(x[2]>0 for x in case['points'][-1]['readers'])
    print(json.dumps(cases))


if __name__=='__main__':
    main()
