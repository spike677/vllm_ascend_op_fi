"""Run only in an isolated wheel installation. Mock hardware and vLLM, never site selection."""
import asyncio
import hashlib
from importlib import metadata
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace as Obj
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
INSTALL = ROOT/'installed'
if not sys.flags.isolated or 'PYTHONPATH' in os.environ or not INSTALL.is_dir():
    raise RuntimeError('Run the copied fixture with -I and a clean wheel installation.')
if os.name=='nt':
    dll=os.add_dll_directory(os.environ['DCAT_CPU_DLL_DIR'])
sys.path[:0]=[str(INSTALL), str(ROOT), str(ROOT.parent/'cpu21-dependencies')]

import numpy as np
import torch
from dcatpfi_tools import b3_cli
from dcatpfi_tools.service_control import Controller
from fault_injection.b3.service_worker import ServiceExtension
from test_service20 import Engine, OWNER
from test_squeeze_v1_19 import Runner as V1, DeepseekV41Indexer, AscendW8A8DynamicLinearMethod
from test_squeeze_v2_19 import Runner as V2

NAME='b3.row10.scale_overestimate'
GROUP=[16,4,5,14,7,2,11,30]
FULL = (ROOT/'full-preflight.json').is_file()
if FULL:
    from full_index_fixture import full_index
    OUTER, TEXT, REFERENCE = full_index()


def index_layer():
    return REFERENCE['first'] if FULL else 1


class DeepseekV41Config(Obj):
    pass


class V2Step(V2):
    __module__='vllm_ascend.worker.v2.model_runner'

    def execute_model(self,scheduler_output):
        self.prepare_inputs(scheduler_output)
        x = torch.arange(4*2048, dtype=torch.float32).reshape(4,2048)+1
        q,s=self.ops.npu_dynamic_quant(x)
        return self.ops.npu_quant_matmul(q,self.proj.weight,self.proj.weight_scale,pertoken_scale=s)


class V1Step(V1):
    __module__='vllm_ascend.worker.v1.model_runner'

    def execute_model(self,scheduler_output):
        ids=tuple(reversed(scheduler_output.num_scheduled_tokens))
        self.input_batch=Obj(req_ids=ids,num_reqs=len(ids),req_id_to_index={k:i for i,k in enumerate(ids)})
        counts=np.array([scheduler_output.num_scheduled_tokens[k] for k in ids], dtype=np.int32)
        self._prepare_inputs(scheduler_output,counts)
        return self.layer.forward(torch.arange(3*1280,dtype=torch.float32).reshape(3,1280)+1)


def build(rank, members, v41):
    width=len(members)
    model=torch.nn.Module()
    model.language_model=torch.nn.Module()
    m=model.language_model.model=torch.nn.Module()
    depth=REFERENCE['layers'] if v41 and FULL else 4
    m.layers=torch.nn.ModuleList([torch.nn.Module() for _ in range(depth)])
    layer=m.layers[index_layer() if v41 else 3].self_attn=torch.nn.Module()
    if v41:
        runner=V1Step()
        layer.indexer=DeepseekV41Indexer()
        target=runner.layer=layer.indexer.wq_b
        target.forward=runner.forward
        target.weight.data.fill_(1)
        outer=cfg=DeepseekV41Config(model_type='deepseek_v41',architectures=['DeepseekV41ForCausalLM'],
                index_source_layer_ids=[1,2],kv_source_layer_ids=[1,2],
                compress_ratios=[0,2,1,1],num_hidden_layers=4,q_lora_rank=1280,index_n_heads=32,index_head_dim=128)
        if FULL:
            outer, cfg=Obj(**OUTER), Obj(**TEXT)
            assert list(target.weight.shape)==REFERENCE['projection_shape']
            # Alternative sources are deliberate decoys. The installed worker must
            # find the first source, not just accept any index projection.
            for i in REFERENCE['candidates'][1:]:
                attn=m.layers[i].self_attn=torch.nn.Module()
                attn.indexer=DeepseekV41Indexer()
                attn.indexer.wq_b.weight_scale_fp32=attn.indexer.wq_b.weight_scale.detach().float()
    else:
        runner=V2Step()
        target=runner.proj=layer.qkv_proj=torch.nn.Module()
        target.total_num_heads, target.total_num_kv_heads, target.head_size=32,2,256
        target.output_partition_sizes=[8192//width,256,256]
        n=sum(target.output_partition_sizes)
        target.weight=torch.nn.Parameter(torch.full((2048,n),1+members.index(rank),dtype=torch.int8),
                                          requires_grad=False)
        target.weight_scale=torch.nn.Parameter(torch.ones(n,dtype=torch.bfloat16),requires_grad=False)
        target.quant_method=Obj(quant_method=AscendW8A8DynamicLinearMethod())
        outer=Obj(model_type='qwen4_exp',architectures=['Qwen4MoeForConditionalGeneration'])
        cfg=Obj(model_type='qwen4_exp_text',hidden_size=2048,num_attention_heads=16,
                num_key_value_heads=2,head_dim=256,num_hidden_layers=4)
    target.weight_scale_fp32=target.weight_scale.detach().float()
    runner.model=model
    runner.vllm_config=Obj(model_config=Obj(enforce_eager=True,hf_text_config=cfg,hf_config=outer),
         parallel_config=Obj(tensor_parallel_size=width,pipeline_parallel_size=1,data_parallel_size=1,
                             enable_expert_parallel=v41,enable_dbo=False,prefill_context_parallel_size=1),
         cache_config=Obj(enable_prefix_caching=True),
         scheduler_config=Obj(max_num_seqs=16 if v41 else 8,async_scheduling=True),
         speculative_config=None,lora_config=None,kv_transfer_config=None)
    ops=ModuleType('torch_npu')
    ops.get_npu_format=lambda t:29
    ops.npu_dynamic_quant=runner.dq
    def multiply(x1,x2,scale,*,pertoken_scale,**kwargs):
        runner.calls+=1
        assert x2 is target.weight and scale is target.weight_scale
        return (x1.float()*pertoken_scale[:,None]) @ (x2.float()*scale.float())
    ops.npu_quant_matmul=multiply
    runner.ops=ops
    sys.modules['torch_npu']=ops
    torch.npu=Obj(synchronize=lambda:None,get_device_name=lambda i:'CPU_SIMULATION',current_device=lambda:0)
    ps=ModuleType('vllm.distributed.parallel_state')
    ps.get_tp_group=lambda:Obj(ranks=members,rank_in_group=members.index(rank))
    ps.get_ep_group=lambda:Obj(ranks=members[::-1],rank_in_group=members[::-1].index(rank))
    sys.modules['vllm.distributed.parallel_state']=ps
    ext=ServiceExtension()
    ext.rank,ext.model_runner=rank,runner
    return ext,target


def child(rank, members, channel):
    torch.set_num_threads(1)
    actual=metadata.version
    def simulated(k):
        return 'simulated' if k in ('torch-npu','vllm','vllm-ascend') else actual(k)
    while True:
        task=channel.recv()
        if not task:
            return
        stage,payload,trouble=task
        if stage=='identity':
            v41=payload['ep']
            os.environ['DCAT_SERVICE_PROFILE']='v41' if v41 else 'q4'
            ext,target=build(rank, members, v41)
        runner=ext.model_runner
        special=rank==members[1]
        if stage=='step':
            with torch.inference_mode():
                out=runner.execute_model(Obj(num_scheduled_tokens={'a':2,'b':1},total_num_scheduled_tokens=3,
                                             scheduled_spec_decode_tokens={}))
            channel.send(dict(calls=runner.calls,output=hashlib.sha256(out.numpy().tobytes()).hexdigest()))
            continue
        if stage=='resolve' and special and trouble=='geometry':
            target.weight_scale=torch.nn.Parameter(torch.ones(1,dtype=torch.bfloat16),requires_grad=False)
        if stage=='resolve' and special and trouble=='partial_heads':
            # The full index projection is replicated. One rank incorrectly
            # advertises a local slice instead of all index heads.
            cfg=runner.vllm_config.model_config.hf_text_config
            local=cfg.index_n_heads*cfg.index_head_dim//len(members)
            target.weight=torch.nn.Parameter(target.weight[:,:local].contiguous(),requires_grad=False)
        if stage=='resolve' and special and trouble=='moved_owner':
            cfg=runner.vllm_config.model_config.hf_text_config
            cfg.index_source_layer_ids=cfg.index_source_layer_ids[1:]
        if stage=='resolve' and special and trouble=='replica':
            target.weight.data[0,0]=0
        if stage=='resolve' and special and trouble=='wrong_model':
            runner.vllm_config.model_config.hf_config.model_type='unknown'
        if stage=='resolve' and special and trouble=='unknown_runner':
            type(runner).__module__='unreviewed.runner'
        if stage=='applied' and special and trouble=='reject':
            # Make the real pre-write check reject just this worker.
            runner.vllm_config.scheduler_config.max_num_seqs=7
        if stage=='applied' and special and trouble=='recovery' and payload['stamp']['action']=='disable':
            target.weight.data[0,0]=0
        with patch.object(metadata,'version',simulated):
            reply=ext.dcat_service(stage,payload)
        if stage=='drained' and special and trouble=='unknown':
            reply.pop('active_readers',None)
        if stage=='resolve' and special and trouble=='unknown_runner':
            type(runner).__module__='vllm_ascend.worker.v1.model_runner' if v41 else 'vllm_ascend.worker.v2.model_runner'
        channel.send(reply)

class Pool(Engine):
    def __init__(self,size):
        super().__init__()
        self.vllm_config.parallel_config.tensor_parallel_size=size
        self.jobs,self.links=[],[]
        self.members=GROUP[:size]
        self.trouble=None
        ctx=mp.get_context('spawn')
        for rank in self.members:
            parent,local=ctx.Pipe()
            job=ctx.Process(target=child,args=(rank,self.members,local))
            job.start()
            local.close()
            self.links.append(parent)
            self.jobs.append(job)

    async def collective_rpc(self,method,args,timeout):
        assert method=='dcat_service'
        stage,payload=args
        for channel in self.links:
            channel.send((stage,dict(payload,ep=self.ep),self.trouble))
        rows=[]
        for channel in self.links:
            if not channel.poll(70):
                raise TimeoutError('CPU_RANK')
            rows.append(channel.recv())
        if self.trouble=='timeout' and stage=='applied':
            raise asyncio.TimeoutError()
        if self.trouble=='missing' and stage=='drained':
            rows.pop()
        return rows[::-1]

    def finish(self):
        for p in self.links:
            if not p.closed:
                p.send(None)
        for job in self.jobs:
            job.join(30)
            assert job.exitcode==0,job.exitcode


async def exercise(engine,v41,error):
    engine.ep=v41
    engine._dcat_pause,engine.paused,engine.reject_new_requests=None,False,False
    engine.trouble=None
    size=len(engine.members)
    ctl=Controller(engine)
    await ctl.start()
    assert len({i['pid'] for i in ctl.identity})==size
    assert list(ctl.members)==engine.members
    assert all(i['ep']==(engine.members[::-1] if v41 else None) for i in ctl.identity)
    doc=await ctl.command('inspect',dict(name=NAME))
    assert doc['exit_code']==0 and not doc['qualification_granted'],doc
    item=doc['sites'][NAME]
    assert 'SERVICE_READ_ONLY' in item['reason'],item['reason'][:120]
    records=item['discovery']
    expected='language_model.model.layers.'+(f'{index_layer()}.self_attn.indexer.wq_b' if v41 else '3.self_attn.qkv_proj')
    assert set(records)==set(ctl.boots) and all(r['site']==expected for r in records.values())
    for pos,rank in enumerate(engine.members):
        actual=records[str(rank)]['ownership']
        if v41:
            assert actual==dict(layout='replicated',heads=[0,32])
        else:
            assert actual['columns']==([1024,256,256] if size==8 else [4096,256,256])
            assert actual['q']==[pos*16//size,(pos+1)*16//size]
            assert actual['kv']==[pos*2//size,pos*2//size+1]
    payload=dict(owner=OWNER,name=NAME)
    assert (await ctl.command('enable',payload))['exit_code']==4 and not engine.paused
    auth=dict(scope='isolated-development',boots=ctl.boots.copy(),expires=int(time.time())+240,
              targets={NAME:{k:r['witness'] for k,r in records.items()}})
    if error=='stale':
        auth['boots'][str(engine.members[0])]='outdated'
    if error=='expired':
        auth['expires']=int(time.time())-1
    if error=='wrong_target':
        auth['targets'][NAME][str(engine.members[0])]='another-projection'
    trial=ROOT/'trial-simulation.json'
    trial.write_text(json.dumps(auth))
    trial.chmod(0o400)
    os.environ['DCAT_SERVICE_TRIAL_FILE']=str(trial)
    engine.trouble=error
    try:
        if not error:
            invalid=await ctl.command('enable',dict(payload,target_filter={'layers':'700'}))
            assert invalid['code']=='B3_TARGET_FILTER_EMPTY',invalid
            assert (await ctl.command('enable',dict(payload,target_filter={'module_glob':'*wrong*'})))['exit_code']==4
            assert (await ctl.command('enable',dict(payload,target_filter={'other':1})))['exit_code']==4
        baseline=await engine.collective_rpc('dcat_service',('step',{}),30)
        args=b3_cli.parse(['inject', 'quant.scale_overestimate','--layers',str(index_layer()) if v41 else '2-4',
                           '--module-glob','*.indexer.wq_b' if v41 else '*.self_attn.qkv_proj'])
        args.name=b3_cli.internal_name(args.name)
        action,selected=b3_cli.execute(args,lambda action,data:(action,data))
        assert selected['name']==NAME and action=='enable' and selected['target_filter']['layers']==args.layers
        r=await ctl.command(action,selected)
        if error and error!='recovery':
            isolated=error in ('unknown','missing','timeout')
            assert r['exit_code']==(5 if isolated else 4) and engine.paused==isolated,(error,str(r)[:320])
            if error=='reject':
                assert r['recovery_proven'] and all(x['idle_audit'] for x in r['evidence']['rolled_back']['workers'])
            return dict(case=error,exit=r['exit_code'],isolated=isolated,reason=r['code'])
        assert r['exit_code']==0 and not r['qualification_granted'],str(r)[:530]
        assert (await ctl.command('enable',payload))['exit_code']==4
        for n in range(2):
            out=await engine.collective_rpc('dcat_service',('step',{}),30)
            assert all(v['calls']==n+2 and v['output']!=b['output'] for v,b in zip(out,baseline))
        status=await ctl.command('status',{})
        assert all(r['value']['report']['attempts']['hits']==2 for r in status['ranks'])
        assert any('未验证' in line for line in b3_cli.render(Obj(verb='query',name=NAME),status))
        trial.chmod(0o600)
        trial.write_text('{}')
        assert (await ctl.command('clean',{'expected':{}}))['exit_code']==4
        close=await ctl.command('clean',dict(expected=ctl.current))
        if error=='recovery':
            assert engine.paused and close['exit_code']==5 and close['recovery_required'],str(close)[:300]
            return dict(case=error,exit=5,isolated=True,reason=close['code'])
        assert close['exit_code']==0 and not engine.paused and close['recovery_proven'],str(close)[:300]
        assert all(row['bytes_verified'] and row['idle_audit'] for row in close['ranks'])
        after=await engine.collective_rpc('dcat_service',('step',{}),30)
        assert all(a['output']==b['output'] for a,b in zip(after,baseline))
        return dict(case='normal',site=expected,exit=0,consumed_per_rank=2,restored=True,
            ranks=engine.members,ep=ctl.identity[0]['ep'],distinct_processes=len(ctl.identity),
            ownership=[records[str(k)]['ownership'] for k in engine.members],
            software=ctl.identity[0]['software']['sha256'],trial_revoked_before_clean=True)
    finally:
        trial.chmod(0o600)
        trial.unlink()


def main():
    assert __debug__ and Path.cwd().resolve()==ROOT
    os.environ['DCAT_SERVICE_TRIAL_FILE']=str(ROOT/'trial-simulation.json')
    assert not Path(os.environ['DCAT_SERVICE_TRIAL_FILE']).exists()
    wheel,=ROOT.glob('*.whl')
    with ZipFile(wheel) as z:
        files={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if n.endswith('.py')}
    assert all(hashlib.sha256((INSTALL/n).read_bytes()).hexdigest()==h for n,h in files.items())
    results=[]
    if FULL:
        assert hashlib.sha256(wheel.read_bytes()).hexdigest()==REFERENCE['reference_wheel']
    for size in ((8,) if FULL else (8,2)):
        pool=Pool(size)
        try:
            for ep in ((True,) if FULL else (False,True)):
                cases=[None,'missing','unknown','reject','recovery','timeout','stale','geometry',
                       'wrong_model','unknown_runner','expired','wrong_target']+(['replica'] if ep else [])
                if FULL:
                    cases.extend(['partial_heads','moved_owner'])
                for case in cases:
                    value=asyncio.run(exercise(pool,ep,case))
                    results.append(dict(tp=size,expert_parallel=ep,**value))
                    print(size,ep,case,value['exit'],flush=True)
        finally:
            pool.finish()
    result=dict(artifact=hashlib.sha256(wheel.read_bytes()).hexdigest(),files=len(files),
        tests=results,devices_used=False,site_elf=False,qualification_granted=False,
        fixtures={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob('*.py')},
        mocked=['torch_npu and scheduler data','CPU matrix multiplication','vLLM group objects and versions'])
    if FULL:
        result['full_index']=REFERENCE
    (ROOT/'simulated.json').write_bytes((json.dumps(result,indent=2,sort_keys=True)+'\n').encode())


if __name__=='__main__':
    main()
