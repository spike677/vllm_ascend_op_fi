"""Pinned CPU replay of the two installed layer lookup functions, no change to vLLM."""
from __future__ import annotations
import ast
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace as Obj

from service_recovery20 import check
from service_review20 import read_archive, OUTPUT

RUNNER = 'vllm/model_executor/layers/fused_moe/runner/moe_runner.py'
PIN = {
    RUNNER:'20b69fe514bebd6723a1378f89a564c8fec4144c30244101f629c3f32c188183',
    'vllm/forward_context.py':'8dab5a4dee60e46c4e52821667321c9f05c793578af49cddbdb204cf9324c403',
    'vllm/utils/torch_utils.py':'3518e60b59b657fda45bb8df09a05f2fcd78e94ae36a46d58953cd180351c00f',
    'vllm_ascend/models/deepseek_v41/decoder_replay_layers.py':'8c03e8d66d39609b8987c4065825c76b163db79ed9b824d4b8ecd5890d3fc944',
    'vllm_ascend/models/deepseek_v41/model.py':'3575e46a01ab20d839aa7ac1272307dde89802a7e722b7dd55b35e8d2dad03b1',
    'vllm_ascend/ops/fused_moe/fused_moe.py':'d4dfab36e66bd0a2ab9d78b9a867335adfc8cf0c418c93b34f5ccef63df00e27',
    'vllm_ascend/utils.py':'3f4a97c258cdbb2067867846c1d4943f8dac7f3c8a8a789b4a8c8a5dffb924c8',
    'vllm_ascend/ascend_forward_context.py':'bbdc8f9114cd1e47bfc68035491bc4831c314ffccd64b4059c93b4a3b9b2e880',
    'vllm_ascend/worker/v1/model_runner.py':'9a7092b0a88a40692c6e4f7bae31dace61a01de7213ae94af909e597bdaa5ea6'}


def source(path):
    seen = set()
    with tarfile.open(path, 'r|gz') as tar:
        for item in tar:
            if item.name not in PIN:
                continue
            check(item.isfile() and item.name not in seen, 'ARCHIVE_MEMBER')
            data=tar.extractfile(item).read()
            check(sha256(data).hexdigest()==PIN[item.name], 'SOURCE_DRIFT:'+item.name)
            if item.name==RUNNER:
                runner=data
            seen.add(item.name)
    check(seen==set(PIN),'MISSING_SOURCE')
    return runner


def exercise(runner, layers, cut, *, compact, fast=True):
    # Run unmodified pinned method bodies, not a model and not framework startup.
    tree=ast.parse(runner)
    get,=[x for x in tree.body if getattr(x,'name',None)=='get_layer_from_name']
    cls,=[x for x in tree.body if getattr(x,'name',None)=='MoERunner']
    encode,=[x for x in cls.body if getattr(x,'name',None)=='_encode_layer_name']
    check((get.lineno,encode.lineno)==(72,519),'SOURCE_LINES')
    order=[f'layers.{i}.mlp.experts' for i in range(layers)]
    objects={name:Obj(layer_name=name,i=i) for i,name in enumerate(order)}
    ctx=Obj(no_compile_layers=objects,all_moe_layers=order if fast else None,moe_layer_index=0)
    env=dict(MoERunnerInterface=Obj,_USE_LAYERNAME=False,
             get_forward_context=lambda:ctx,is_forward_context_available=lambda:True)
    exec(compile(ast.Module([get,encode],type_ignores=[]),RUNNER,'exec'),env)
    actual=[]
    for i,name in enumerate(order):
        if compact and i==cut:
            # Independent forward context in V1 _decoder_replay_context, not a graph.
            ctx=Obj(no_compile_layers=objects,all_moe_layers=order if fast else None,moe_layer_index=0)
        ref=env['_encode_layer_name'](objects[name])
        actual.append(env['get_layer_from_name'](ref).i)
    return actual


if __name__=='__main__':
    local=Path('.codex-tmp/dcat-blue-1215-service-vrl21')
    data,_,info=read_archive(local)
    ident=json.loads(data['device/attempt-0/load-0/one.json'])['identity']
    check(all(x['versions']['torch']=='2.10.0+cpu' and x['runtime']['runner']=='v1' for x in ident)
          and b"'fast_moe_cold_start': True" in data['device/trial.log']
          and b'layers 3-3 keep each prefill\'s last 128 tokens' in data['device/trial.log'],'PROFILE')
    a,b=[source(Path(x)) for x in sys.argv[1:]]
    check(a==b,'STACK_DIFF')
    res=dict(source=PIN,archive=info['archive'],scope='CPU object lookup under explicit nested context assumptions',
             hardware_causality='not established',actual_worker_layer_observed=False,devices_used=False,
             qualification_granted=False)
    for n,cut in ((4,3),(40,21)):
        normal=exercise(a,n,cut,compact=False)
        compact=exercise(a,n,cut,compact=True)
        control=exercise(a,n,cut,compact=True,fast=False)
        check(control==normal==list(range(n)) and compact[:cut]==normal[:cut] and
              compact[cut:]==list(range(n-cut)), 'REPLAY_COUNTEREXAMPLE')
        res[str(n)]=dict(normal=normal,compact=compact,explicit_names=control,cut=cut)
        print(n,cut,'actual objects in CPU fixture',compact)
    (OUTPUT/'moe-replay64.json').write_bytes((json.dumps(res,indent=2)+'\n').encode())
