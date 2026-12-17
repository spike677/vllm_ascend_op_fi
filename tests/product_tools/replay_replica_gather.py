"""Exercise exact, reviewed Qwen4 archive methods in isolated CPU tests.

Copy this file and its test helpers alongside the isolated installation.
Provide the two archived prepare_finalize sources as positional arguments.
Only the reviewed AST nodes run. No code is added to the installation.
"""
import ast
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace as NS
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_readonly_dp2 import ROOT, check, digest, installation
from fault_injection.b3.service_catalogue import CONTRACTS, describe
from replica_gather import gather_step
from test_replica_gather import BOOTS, transport
import torch


REVIEWED = '9aa06a2d841b8e2cb54fb66c5a760a35ea04870ad78bf02252c7593e8eaf95b1'
NAMES = {'_use_ep_sequence_parallel','prepare','_prepare_with_dp_group',
         'finalize','_finalize_with_dp_group'}


def source_methods(path):
    from hashlib import sha256
    raw = path.read_bytes()
    check(sha256(raw).hexdigest() == REVIEWED, 'UNREVIEWED_SOURCE')
    cls, = [n for n in ast.parse(raw).body if isinstance(n,ast.ClassDef)
            and n.name=='PrepareAndFinalizeWithAllGather']
    methods = [n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name in NAMES]
    check(len(methods) == len(NAMES) and {n.name for n in methods} == NAMES
          and not any(n.decorator_list for n in methods), 'METHODS')
    context = NS()
    current = threading.local()
    env = dict(nn=torch.nn,torch=torch, QuantType=NS(NONE=None), MoEPrepareOutput=NS,
               _EXTRA_CTX=context,get_dp_group=lambda:current.group)
    exec(compile(ast.Module(body=methods,type_ignores=[]),path.name,'exec'),env)
    return type('Replay',(),{name:env[name] for name in NAMES}),context,current


class TwoSides:
    def __init__(self):
        self.ready = threading.Barrier(2,timeout=5)
        self.sent = {}

    def exchange(self, op, engine, value):
        self.sent[op,engine] = value.clone()
        self.ready.wait()
        return tuple(self.sent[op,e] for e in range(2))


class Group:
    def __init__(self, peers, engine):
        self.peers, self.engine = peers, engine
        self.sequence = []

    def all_gather(self, value, dim):
        check(dim==0 and len(self.sequence)<2,'GATHER_AXIS')
        op = ('hidden','gate')[len(self.sequence)]
        self.sequence.append(op)
        return torch.cat(self.peers.exchange(op,self.engine,value),dim=0)

    def reduce_scatter(self, value, dim):
        check(dim==0 and self.sequence==['hidden','gate'],'SCATTER_ORDER')
        self.sequence.append('output')
        parts = self.peers.exchange('output',self.engine,value)
        self.output = (parts[0]+parts[1]).chunk(2,dim=0)[self.engine].clone()
        return self.output


def exercise(path):
    cls, context, current = source_methods(path)
    handlers = [cls(),cls()]
    results = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for counts in ((3,1),(3,0),(0,2),(1,1),(0,0)):
            domain, records = transport(counts)
            peers = TwoSides()
            context.max_tokens_across_dp = max(1,*counts)
            def apply(r):
                e = r['engine']
                handler = handlers[e]
                group = current.group = Group(peers,e)
                handler.moe_config=NS(dp_size=2,dp_group=group,pcp_size=1,is_sequence_parallel=False)
                prepared = handler.prepare(r['local_hidden'],r['local_gate'])
                returned = handler.finalize(r['combined'],reduce_results=False)
                check(prepared.router_logits.data_ptr()!=r['local_gate'].data_ptr(),'LOCAL_ALIAS')
                check(group.sequence==['hidden','gate','output'],'SEQUENCE')
                r.update(prepared_gate=prepared.router_logits,prepared_hidden=prepared.hidden_states,
                         reduce_scatter_arg=peers.sent['output',e],scattered=group.output,
                         finalized=returned,local_reader=returned.clone())
            list(pool.map(apply,records))
            step = gather_step(domain,BOOTS,0,records)
            results.append(dict(actual_lengths=list(step.local_valid),local_tensor_lengths=list(step.local_rows),
                                packed=records[0]['prepared_hidden'][:,0].int().tolist(),
                                outputs=[r['finalized'][:,0].int().tolist() for r in records],
                                active=list(step.active), gate_same_pointer=False))
    return results


def run(paths):
    report = installation()
    check(len(paths)==2,'STACKS')
    for module in ('fault_injection.b3.service_dispatch_ops','fault_injection.b3.quant_squeeze',
                   'fault_injection.b3.service_catalogue'):
        check(Path(sys.modules[module].__file__).resolve().is_relative_to(ROOT/'installed'),'REPO')
    stacks = {k:exercise(p) for k,p in zip(('q2','q3'),paths)}
    tests = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromNames(
        ['test_replica_gather','test_replica_routes','test_replica_tp1','test_replica_expert_inventory']))
    check(tests.wasSuccessful() and not tests.skipped,'TESTS')
    report.update(stacks=stacks, archive_source=REVIEWED, methods=sorted(NAMES),
                  routing_proven=False, device_execution=False, reader_simulated=True,
                  model_loaded=False, qualification_granted=False, tests=tests.testsRun,
                  simulated_collective=True,
                  tools={p.name:digest(p) for p in ROOT.glob('*.py')},
                  contracts={key:{k:v for k,v in describe(key,'q4').items()
                             if k in ('name','row','semantic_version','consumer','adapter_version')}
                             for key in sorted(CONTRACTS)})
    print(json.dumps(report,ensure_ascii=True,sort_keys=True))


if __name__=='__main__':
    run(list(map(Path,sys.argv[1:])))
