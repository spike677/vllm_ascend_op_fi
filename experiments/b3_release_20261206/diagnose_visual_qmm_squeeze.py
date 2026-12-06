"""CPU-only reproduction and proposed predicate; does not patch the product."""
import hashlib,json,inspect,types
import torch
from fault_injection.b3.quant import QuantMode,same

@torch.library.custom_op('rc1_pair_diagnostic::npu_dynamic_quant',mutates_args=())
def dq(x:torch.Tensor)->tuple[torch.Tensor,torch.Tensor]:
    scale=x.float().abs().amax(dim=-1)/127
    return (x.float()/scale.unsqueeze(-1)).round().clamp(-128,127).to(torch.int8),scale

@torch.library.custom_op('rc1_pair_diagnostic::npu_quant_matmul',mutates_args=())
def qmm(x1:torch.Tensor,x2:torch.Tensor,scale:torch.Tensor,pertoken_scale:torch.Tensor)->torch.Tensor:
    return ((x1.float()@x2.float())*scale.reshape(1,-1)*pertoken_scale.reshape(-1,1)).to(torch.bfloat16)

def proposed_pair(actual_q,actual_scale,pair):
    q,scale=pair
    if same(actual_q,q) and same(actual_scale,scale):return True
    if q.ndim!=3 or scale.ndim!=2 or q.shape[1]!=1 or scale.shape[1]!=1:return False
    if tuple(q.shape[:-1])!=tuple(scale.shape):return False
    return same(actual_q,q.squeeze(1)) and same(actual_scale,scale.squeeze(1))

rows=[]
for shape in ((4,64),(4,1,64)):
    x=torch.arange(1,1+4*64,dtype=torch.float32).reshape(shape).to(torch.bfloat16)
    w=torch.ones((64,8),dtype=torch.int8);ws=torch.ones(8)
    r=types.SimpleNamespace(recipe={'handler':'accumulation_range'},indices={'site':0},counts=torch.zeros((1,3),dtype=torch.int64),pending={},request_ids=['one'],failure=None,acceptance_trace=None)
    mode=QuantMode(r,'site',x)
    with mode:
        q,s=dq(x)
        aq,ap=(q.squeeze(1),s.squeeze(1)) if s.dim()==2 else (q,s)
        result=qmm(aq,w,ws,ap)
    expected_failure=None if len(shape)==2 else 'B3_REAL_QMM_PAIR_UNPROVEN'
    assert r.failure==expected_failure
    assert mode.calls==(1 if len(shape)==2 else 0)
    rows.append(dict(input_shape=shape,quant_shape=list(q.shape),scale_shape=list(s.shape),qmm_quant_shape=list(aq.shape),qmm_scale_shape=list(ap.shape),failure=r.failure,calls=mode.calls,counts=r.counts.tolist(),same_storage=q.data_ptr()==aq.data_ptr(),proposed_exact_view=proposed_pair(aq,ap,(q,s))))
q=torch.arange(256,dtype=torch.int16).to(torch.int8).reshape(4,1,64);s=torch.ones(4,1)
cases={
    'exact_squeeze':proposed_pair(q.squeeze(1),s.squeeze(1),(q,s)),
    'copied_quant':proposed_pair(q.squeeze(1).clone(),s.squeeze(1),(q,s)),
    'copied_scale':proposed_pair(q.squeeze(1),s.squeeze(1).clone(),(q,s)),
    'wrong_stride':proposed_pair(q.squeeze(1).as_strided((4,64),(1,4)),s.squeeze(1),(q,s)),
    'partial_rows':proposed_pair(q.squeeze(1)[1:],s.squeeze(1)[1:],(q,s)),
    'wrong_axis':proposed_pair(q.reshape(1,4,64).squeeze(0),s.reshape(1,4).squeeze(0),(q.reshape(1,4,64),s.reshape(1,4))),
}
assert cases['exact_squeeze'] and not any(v for k,v in cases.items() if k!='exact_squeeze')
path=inspect.getsourcefile(QuantMode)
print(json.dumps(dict(status='CPU_ROOT_CAUSE_REPRODUCED',product_changed=False,npu_used=False,product_file=path,product_sha256=hashlib.sha256(open(path,'rb').read()).hexdigest(),cases=rows,proposed_predicate_checks=cases),indent=2))
