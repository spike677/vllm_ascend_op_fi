"""Offline source-pinned configuration replay. No entry point or device calls."""
from __future__ import annotations

import ast
from copy import deepcopy
from enum import Enum
from hashlib import sha256
import json
import logging
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import patch
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_readonly_dp2 import installation, ROOT, digest, check
from fault_injection.b3 import service_moe as moe
from test_replica_expert_inventory import fixture, observe
from test_service_replicas import topology
from replica_routes import allgather_layout
import os

PINS = {
    'q4': ('0faab10a4965c61ed718c2077a9e50a06d42489b65e058d8cbe6f5df1b57f7a0',
           'd4f904ed74a1145e0bb678fe1be38c6ea8f71544870f761d20898197bedc0356'),
    'v41': ('575248839aa351e8a1ab47a0965882b32c35932eb3e6e780271606e5b3451d9d',
            'ddc92bf76eabaf0465e2dc515b844293c16691bb6e66f92a45e47c4956b6e328')
}
PATCH_SHA = '9e9da2af17be05caa7e4684cf1fb35081b8cf9448a44b614d46b9b40b3ab7665'
BASE = 'vllm/model_executor/layers/fused_moe/'
SP = 'vllm_ascend/patch/platform/patch_parallel_config.py'
COMM = moe.PREFIX+'moe_comm_method'
PREP = moe.PREFIX+'prepare_finalize'


def replay(root, stack):
    model = 'q4' if stack.startswith('q') else 'v41'
    pointers, ranges = {}, {}
    state = NS(dp=0, local=0)
    mode = Enum('Comm', 'ALLGATHER').ALLGATHER
    env = dict(logger=logging.getLogger(__name__),get_dp_group=lambda:NS(rank_in_group=state.dp),
               get_tensor_model_parallel_rank=lambda:state.local)

    def methods(file, h, owner, names):
        src=(root/stack/file).read_bytes()
        check(sha256(src).hexdigest()==h,'SOURCE '+file)
        pointers[file]=h
        tree=ast.parse(src)
        if owner:
            tree,=[c for c in tree.body if isinstance(c,ast.ClassDef) and c.name==owner]
        nodes=[f for f in tree.body if isinstance(f,ast.FunctionDef) and f.name in names]
        check(len(nodes)==len(names) and {f.name for f in nodes}==set(names),'MEMBERS')
        ranges.setdefault(file,{}).update({(owner+'.' if owner else '')+f.name:[f.lineno,f.end_lineno]
                                           for f in nodes})
        # Only the reviewed functions. Module bodies and platform registrations never run.
        exec(compile(ast.Module(body=nodes,type_ignores=[]),file,'exec'),env)
        return {n:env[n] for n in names}

    config,layer=PINS[model]
    props = ('is_sequence_parallel','tp_size','dp_size','ep_size','pcp_size','sp_size',
             'tp_rank','dp_rank','pcp_rank','ep_rank')
    parallel='FusedMoEParallelConfig'
    env[parallel]=type(parallel,(NS,),methods(BASE+'config.py',config,parallel,
                                 ('is_sequence_parallel','make','flatten_tp_across_dp_and_pcp')))
    cfg=type('Config',(NS,),methods(BASE+'config.py',config,'FusedMoEConfig',props))
    methods(BASE+'layer.py',layer,None,('make_parallel_config',))
    methods(SP,PATCH_SHA,None,('_use_sequence_parallel_moe',))
    comm,prep=ModuleType(COMM),ModuleType(PREP)
    for mod in (comm,prep):
        mod.__file__=str(root/stack/(mod.__name__.replace('.','/')+'.py'))
    methods(COMM.replace('.','/')+'.py',moe.SOURCES[model][COMM],None,('_moe_config_key',))
    wrapper='PrepareAndFinalizeWithAllGather'
    prepare=type(wrapper,(NS,),dict(methods(PREP.replace('.','/')+'.py',moe.SOURCES[model][PREP],
                                      wrapper,('_use_ep_sequence_parallel',)),__module__=PREP))

    cases=[]
    with patch.dict(sys.modules,{COMM:comm,PREP:prep}):
        for width in ((1,2) if model=='q4' else (8,)):
            for backend in ('allgather_reducescatter','offline-unlisted'):
                pc=NS(tensor_parallel_size=width,enable_expert_parallel=True,enable_eplb=False,
                      mori_ep_v2=False,all2all_backend=backend)
                enabled=env['_use_sequence_parallel_moe'](pc)
                check(enabled is (width>1 and backend=='allgather_reducescatter'),'PATCH_RESULT')
                with patch.dict(os.environ,DCAT_SERVICE_PROFILE=model,DCAT_DISCOVERY_RUN_ID='a'*32):
                    expected=[r for dp in range(2) for r in topology(width,dp,0)['tp']]
                ep=[]
                rejected=0
                for state.dp in (0,1):
                    for state.local in range(width):
                        parallel_config=env['make_parallel_config'](width,2,1,enabled,pc)
                        run,ident,expert=fixture(model,state.dp,state.local,4 if model=='q4' else 8,
                                                 sp=enabled,tp=width,ep_members=expected)
                        record=cfg(moe_parallel_config=parallel_config,
                                   num_experts=expert.moe_config.num_experts,
                                   num_local_experts=expert.moe_config.num_local_experts)
                        expert.moe_config=record
                        stage=prepare(moe_config=record)
                        key=env['_moe_config_key'](mode,record)
                        comm._MoECommMethods={key:NS(moe_config=record,prepare_finalize=stage)}
                        info=observe(run,ident)
                        reg=info['registry']['registered']['ALLGATHER']
                        seen=reg['prepare_layout']
                        check(reg['prepare']['source_matches_registration'] and reg['same_expert_config']
                              and reg['same_comm_config'] and info['expert_layout']==seen
                              and seen['is_sequence_parallel'] is stage._use_ep_sequence_parallel()
                              and seen['is_sequence_parallel'] is enabled and seen['tp_size']==1
                              and seen['dp_size']==2 and seen['dp_rank']==state.dp
                              and seen['ep_size']==2*width and seen['sp_size']==(width if enabled else 1)
                              and info['actual_dispatch'] is None, 'CONFIGURATION')
                        reviewed=allgather_layout(ident,info)
                        check(not reviewed['dispatch_proven'] and not reviewed['consumption_proven']
                              and reviewed['same_config'] is True, 'SCOPE')
                        ep.append(reviewed['ep_index'])
                        wrong=deepcopy(ident)
                        wrong['ep']=wrong['replica']['ep']=expected[::-1]
                        try:
                            allgather_layout(wrong,info)
                        except ValueError as exc:
                            check(str(exc)=='EXPERT_OWNER_LAYOUT','UNEXPECTED_FAILURE')
                            rejected+=1
                        else:
                            raise AssertionError('REVERSED_EP_ACCEPTED')
                check(sorted(ep)==list(range(2*width)) and rejected==len(ep), 'EP_COVERAGE')
                cases.append(dict(service_tp=width, service_dp=2, expert_tp=seen['tp_size'],
                                  ep_indices=ep, members=expected, rejected_reversals=rejected,
                                  sp_size=seen['sp_size'], backend=backend,
                                  use_ep_prepare=enabled, observed_dispatch=False))
    return dict(reviewed=pointers,lines=ranges,cases=cases)


if __name__=='__main__':
    check(not sys.flags.optimize and len(sys.argv)==2,'VALIDATION_ENV')
    target=Path(sys.argv[1]).resolve()
    result=installation()
    check(Path(moe.__file__).resolve().is_relative_to(ROOT/'installed'),'INSTALL')
    stacks={key:replay(target,key) for key in ('q2','q3','v2','v3')}
    suite=unittest.defaultTestLoader.loadTestsFromNames(['test_replica_expert_inventory','test_replica_tp1'])
    tests=unittest.TextTestRunner().run(suite)
    check(tests.wasSuccessful() and not tests.skipped,'TESTS')
    result.update(stacks=stacks, tests=tests.testsRun,
                  fixture_sources={p.name:digest(p) for p in ROOT.glob('*.py')},
                  devices_used=False, product_control=False, trial=False, observed_routing=False,
                  registration_simulated=True, qualification_granted=False)
    print(json.dumps(result,sort_keys=True))
