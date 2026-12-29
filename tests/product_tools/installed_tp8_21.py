"""Isolated group fixture. Only provide synthetic runners, no launch or control commands."""
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace as Obj

ROOT = Path(__file__).resolve().parent
INSTALL = ROOT/'installed'
if not sys.flags.isolated or 'PYTHONPATH' in os.environ or not INSTALL.is_dir():
    raise RuntimeError('Run the copied fixture with -I and a clean wheel installation.')
if os.name=='nt':
    dll=os.add_dll_directory(os.environ['DCAT_CPU_DLL_DIR'])
sys.path[:0]=[str(INSTALL), str(ROOT), str(ROOT.parent/'cpu21-dependencies')]

import numpy as np
import torch
from fault_injection.b3.service_worker import ServiceExtension


class AscendW8A8DynamicLinearMethod:
    act_quant_type = torch.int8


class DeepseekV41Indexer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.width = 32, 128
        m = self.wq_b = torch.nn.Module()
        m.weight = torch.nn.Parameter(torch.zeros(1280, 4096, dtype=torch.int8), requires_grad=False)
        m.weight_scale = torch.nn.Parameter(torch.ones(4096, dtype=torch.bfloat16), requires_grad=False)
        m.quant_method = Obj(quant_method=AscendW8A8DynamicLinearMethod())


class V1:
    def __init__(self):
        self.use_dcp, self.dcp_size = False, 1
        self.vllm_config = Obj(model_config=Obj(enforce_eager=True),
            parallel_config=Obj(prefill_context_parallel_size=1, pipeline_parallel_size=1,
                                data_parallel_size=1, enable_dbo=False),
            speculative_config=None, lora_config=None, kv_transfer_config=None)
        self.ops = Obj(npu_dynamic_quant=self.dq, npu_quant_matmul=self.qmm)
        self.layer = Obj(forward=self.forward, weight=torch.eye(4,dtype=torch.int8),
                         weight_scale=torch.ones(4,dtype=torch.bfloat16))
        self.calls = 0
        self.issue = None

    def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        n = scheduler_output.total_num_scheduled_tokens
        self.num_scheduled_tokens = Obj(np=num_scheduled_tokens)
        self.query_start_loc = Obj(np=np.cumsum([0,*num_scheduled_tokens]))
        self.req_indices = Obj(np=np.repeat(np.arange(len(num_scheduled_tokens)),num_scheduled_tokens))
        if self.issue=='bad_index':
            self.req_indices.np[0]=1
        return None,None,n

    def dq(self,x,dst_type):
        s = x.abs().amax(1)/127
        return torch.round(x/s[:,None]).to(dst_type),s

    def qmm(self,x1,x2,scale,*,pertoken_scale,output_dtype,bias):
        self.calls += 1
        if self.issue=='consumer':
            raise RuntimeError('QMM_FAULT')
        return (x1.float()*pertoken_scale[:,None]).to(output_dtype)

    def forward(self,x):
        operand=x.clone() if self.issue=='substitution' else x
        q,s=self.ops.npu_dynamic_quant(operand,dst_type=torch.int8)
        return self.ops.npu_quant_matmul(q,self.layer.weight,self.layer.weight_scale,
                                        pertoken_scale=s,bias=None,output_dtype=x.dtype)

    def execute_model(self,scheduler_output):
        ids=tuple(reversed(scheduler_output.num_scheduled_tokens))
        self.input_batch=Obj(req_ids=ids,num_reqs=len(ids),req_id_to_index={k:i for i,k in enumerate(ids)})
        counts=np.array([scheduler_output.num_scheduled_tokens[k] for k in ids], dtype=np.int32)
        self._prepare_inputs(scheduler_output,counts)
        n=scheduler_output.total_num_scheduled_tokens+int(self.issue=='padded')
        x=torch.tensor([[2.,4.,8.,-10.]]).repeat(n,1)
        x[-1,3]=-500.
        return self.layer.forward(x)


class V2:
    def __init__(self):
        self.req_states = Obj(req_id_to_index={})
        self.proj = Obj(weight=torch.eye(4,dtype=torch.int8),weight_scale=torch.ones(4))
        self.fail = False
        self.calls = 0
        self.ops = Obj(npu_dynamic_quant=self.dq,npu_quant_matmul=self.qmm)

    def dq(self,x,**kwargs):
        sc = x.abs().amax(1)/127
        return torch.round(x/sc[:,None]).to(torch.int8),sc

    def qmm(self,x1,x2,scale,*,pertoken_scale):
        self.calls += 1
        if self.fail:raise RuntimeError('NATIVE')
        return x1.float()*pertoken_scale[:,None]

    def prepare_inputs(self,scheduler):
        planned=scheduler.num_scheduled_tokens
        n=len(planned)
        self.req_states.req_id_to_index={key:i for i,key in enumerate(planned)}
        return Obj(num_reqs=n,req_ids=list(planned),num_tokens=sum(planned.values()),num_draft_tokens=0,
                   num_scheduled_tokens=np.array(list(planned.values())),idx_mapping_np=np.arange(n),
                   query_start_loc_np=np.cumsum([0,*planned.values()]))

    def execute_model(self,scheduler,invalid=False):
        self.prepare_inputs(scheduler)
        n=sum(scheduler.num_scheduled_tokens.values())
        source=torch.tensor([[1.,2.,4.,-100.]]).repeat(n+1,1)
        source[n-1,3]=-500
        source[n,3]=-900
        extra={'smooth_scales':torch.ones(1)} if invalid else {}
        q,s=self.ops.npu_dynamic_quant(source,**extra)
        return self.ops.npu_quant_matmul(q,self.proj.weight,self.proj.weight_scale,pertoken_scale=s)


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
