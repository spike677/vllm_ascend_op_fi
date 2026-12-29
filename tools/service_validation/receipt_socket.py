"""Run a single isolated Linux socket exercise against the installed tools.

The four reply slots are synthetic payloads for transport testing only.
No model, live service address, device, grant or framework plugin is used.
"""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exercise_body(action):
    from fault_injection.b3.service_expert_pages import partition
    # Approximate the 80-step witness footprint with deterministic ASCII.
    # Never deserialize this transport filler as a Worker observation.
    paths=[f'layer.{i}' for i in range(40)]
    items=[]
    for rank in (15,7,19,11):
        boot=f'cpu-{rank}'
        frames=[]
        for path in paths:
            key=digest(f'{path}/{rank}'.encode())
            frames.append(dict(size=1170000,sha256=key,data=key*9000))
        report=dict(pending_join=False,first_failure=None,recovery_required=False,epoch='synthetic',
                    paths=paths,frames=frames,column_pages=partition(frames),
                    column_returns={s:dict(steps=80) for s in paths})
        items.append(dict(rank=rank,boot=boot,ok=True,final=report))
    if action=='status':
        return dict(exit_code=0,identity=[dict(rank=x['rank']) for x in items],ranks=[
            dict(rank=x['rank'],ok=True,value=dict(report=x['final'])) for x in items])
    return dict(exit_code=0,outcome='applied',recovery_proven=True,
                evidence=dict(applied=items,prepared_workers=[dict(rank=x['rank'],boot=x['boot'],
                    report=dict(frame_source='applied.final.prefix.v1')) for x in items]))


async def check():
    from dcatpfi_tools import service_socket as uds
    from dcatpfi_tools.service_ep_wire import _json
    from fault_injection.b3.service_expert_pages import PAGE_BYTES
    assert 'DCAT_SERVICE_SOCKET' not in os.environ and 'DCAT_SERVICE_ENABLED' not in os.environ
    checked=[]
    calls=[]
    class Stub:
        pair=('q4',2)
        ep_layers=True

        async def command(self,action,payload):
            assert payload=={} and action in ('status','clean')
            calls.append(action)
            return exercise_body(action)

    with tempfile.TemporaryDirectory() as tmp:
        node=Path(tmp)/'proof.sock'
        os.environ['DCAT_SERVICE_SOCKET']=str(node)
        try:
            endpoint=uds.LocalControl(Stub())
            await endpoint.start()
            try:
                assert node.is_socket() and node.stat().st_mode&0o777==0o600
                for action in ('status','clean'):
                    expected=_json(exercise_body(action))
                    size,sha=len(expected),digest(expected)
                    del expected
                    assert size>uds.MAX_RESPONSE
                    start=time.monotonic()
                    value=await asyncio.to_thread(uds.call,action,{})
                    cost=time.monotonic()-start
                    raw=_json(value)
                    assert size==len(raw) and sha==digest(raw)
                    checked.append(dict(verb=action,bytes=size,sha256=sha,seconds=round(cost,4)))
                    del raw,value
                assert calls==['status','clean']
            finally:
                await endpoint.close()
            assert not node.exists() and not endpoint.handlers
        finally:
            del os.environ['DCAT_SERVICE_SOCKET']
    return dict(socket_limit=uds.MAX_RESPONSE,page_limit=PAGE_BYTES,calls=calls,
                exact=checked,socket_removed=True,devices_used=False,service_contacted=False,
                payload='synthetic transport only',qualification_granted=False)


if __name__=='__main__':
    assert sys.flags.isolated and __debug__ and sys.platform=='linux' and len(sys.argv)==2
    install=Path(sys.argv[1]).resolve(strict=True)
    sys.path.insert(0,str(install))
    from dcatpfi_tools import service_socket,service_ep_wire
    from fault_injection.b3 import service_expert_pages
    files={}
    for mod in (service_socket,service_ep_wire,service_expert_pages):
        path=Path(mod.__file__).resolve()
        files[path.relative_to(install).as_posix()]=digest(path.read_bytes())
    result=asyncio.run(check())
    print(json.dumps(dict(result,installed=files),sort_keys=True))
