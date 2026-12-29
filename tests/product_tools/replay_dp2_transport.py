"""Offline transport test. Use reviewed source methods and simulated replies only."""
from __future__ import annotations

import ast
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from types import MethodType
import unittest


ROOT=Path(__file__).resolve().parent
if not sys.flags.isolated or 'PYTHONPATH' in os.environ or not (ROOT/'installed').is_dir():
    raise RuntimeError('CLEAN_INSTALL_REQUIRED')
sys.path.insert(0,str(ROOT))
import installed_tp8_21 as fixture
from test_service_replicas import MockCore
from dcatpfi_tools.service_discovery import snapshot
from dcatpfi_tools.service_replicas import ReplicaDiscovery


CLIENT='vllm/v1/engine/core_client.py'
ARCHIVES=(('q2','q4-a2'),('q3','q4-a3'),('v2','v41-a2'),('v3','v41-a3'))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def transport(core, raw, expected):
    check(sha256(raw).hexdigest()==expected,'UNREVIEWED_CLIENT')
    tree=ast.parse(raw)
    entries=[]
    for owner,meth in [('AsyncMPClient','call_utility_all_async'),
                       ('AsyncMPClient','collective_rpc_async'),('DPLBAsyncMPClient','call_utility_async')]:
        cls,=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name==owner]
        node,=[n for n in cls.body if isinstance(n,ast.AsyncFunctionDef) and n.name==meth]
        check(not node.decorator_list, 'UNEXPECTED_DECORATOR')
        entries.append(node)
    space={'asyncio':asyncio}
    exec(compile(ast.Module(body=entries,type_ignores=[]),CLIENT,'exec'),space)
    for node in entries:
        setattr(core,node.name,MethodType(space[node.name],core))
    return {node.name:node.lineno for node in entries}


class Replay(MockCore):
    mode=None

    async def _call_utility_async(self, method, *args, engine):
        number=int.from_bytes(engine,'little')
        rpc,timeout,(stage,payload),kwargs=args
        check((method,rpc,kwargs)==('collective_rpc','dcat_service',None),'UTILITY')
        self.log.append((stage,number))
        if number==1:
            if self.mode=='offline':
                raise ConnectionError('SECOND_ENGINE_OFFLINE')
            if self.mode=='timeout':
                await asyncio.sleep(2)
        rows=[self.worker(number,i,stage,payload) for i in range(self.width)]
        if number==1 and self.mode==stage:
            rows[-1]['ok']=False
        return rows


async def run(sources, root):
    report={}
    for key,stack in ARCHIVES:
        digest=sources[stack]['files'][CLIENT]['sha256']
        raw=(root/key/CLIENT).read_bytes()
        os.environ.update(DCAT_SERVICE_PROFILE='q4' if key.startswith('q') else 'v41',
                          DCAT_DISCOVERY_RUN_ID=os.urandom(16).hex())
        core=Replay(2 if key.startswith('q') else 8)
        core.core_engines=(b'\x00\x00',b'\x01\x00')
        core.engine_ranks_managed=(0,1)
        methods=transport(core,raw,digest)
        core.mode='identity'
        partial=await core.collective_rpc_async('dcat_service',args=('identity',{}))
        check(core.log==[('identity',0),('identity',1)] and all(r['ok'] for r in partial)
              and len(partial)==core.width, 'SINGLE_RESULT_CONTROL')
        failures={}
        for mode in ('identity','resolve','status','offline','timeout',None):
            core.log.clear()
            core.mode=mode
            ctl=ReplicaDiscovery(core,core.args,timeout=.1 if mode=='timeout' else 4)
            try:
                await ctl.start()
                group=await snapshot(ctl,[fixture.NAME],phase='startup')
            except (ValueError, ConnectionError,asyncio.TimeoutError) as error:
                if mode in ('identity','resolve','status'):
                    check(str(error)=='DP2_REPLY_1' and core.log[-1][0]==mode,'WRONG_ERROR')
                elif mode=='offline':
                    check(isinstance(error,ConnectionError),'WRONG_ERROR')
                elif mode=='timeout':
                    check(isinstance(error,asyncio.TimeoutError),'WRONG_ERROR')
                else:
                    raise
                failures[mode]=type(error).__name__+' '+str(error)
            else:
                check(mode is None and len(group['sites'])==2*core.width and
                      not group['qualification_granted'] and core.log==
                      [(s,i) for s in ('identity','resolve','status') for i in (0,1)],'UNSAFE_SUCCESS')
        report[stack]=dict(client_sha256=digest, methods=methods,first_only=len(partial),
                           explicit_workers=len(group['status']),failures=failures)
    return report


if __name__=='__main__':
    # The packaged selector and the mocked transport are tested separately.
    # MockCore uses a synthetic software digest, so mock only that comparison.
    from unittest.mock import patch
    with patch('fault_injection.b3.service_worker.software',return_value={'sha256':'digest'}):
        client_report=asyncio.run(run(json.loads((ROOT/'native-sources.json').read_bytes()),ROOT/'clients'))
    tested=unittest.defaultTestLoader.loadTestsFromName('test_service_replicas')
    result=unittest.TextTestRunner().run(tested)
    check(result.wasSuccessful() and not result.skipped,'REGRESSION')
    wheel,=ROOT.glob('*.whl')
    data=dict(stacks=client_report,wheel=sha256(wheel.read_bytes()).hexdigest(),cpu=True,
              worker_replies='simulated',devices_used=False,qualification_granted=False,
              tests=result.testsRun,script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    (ROOT/'transport.json').write_bytes((json.dumps(data,sort_keys=True,indent=2)+'\n').encode())
    print('explicit workers', [v['explicit_workers'] for v in client_report.values()])
