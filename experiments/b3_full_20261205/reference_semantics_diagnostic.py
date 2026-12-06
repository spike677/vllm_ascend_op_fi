"""No-model calibration of separate device reference and float64 semantics."""
import hashlib,json,pathlib,sys
import torch,torch_npu
from fault_injection.b3 import primitives,generic
from candidate_reference import acceptance_reference as ref


def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


torch.npu.set_device(0);records=[]
def check(name,producer,actual,reference):
    try:
        expected=reference()
        a=actual();aa=a if isinstance(a,tuple) else (a,);rr=expected if isinstance(expected,tuple) else (expected,)
        pairs=[dict(actual=sha(x),reference=sha(y.value),equal=sha(x)==sha(y.value),semantic=y.semantics) for x,y in zip(aa,rr)]
        records.append(dict(name=name,input_sha256=sha(producer),status='PASSED' if len(aa)==len(rr) and all(p['equal'] for p in pairs) else 'FAILED',pairs=pairs))
    except Exception as error:records.append(dict(name=name,status='FAILED',error=repr(error)))


generator=torch.Generator().manual_seed(42)
for dtype in (torch.float16,torch.bfloat16,torch.float32):
    x=torch.randn((9,2,64),generator=generator).to(dtype).npu()
    for granularity in ('token','head'):
        for form in ('integer','floating'):
            for pre in (None,x*.37):
                options=dict(granularity=granularity,format=form,pre_rope=pre)
                check(f'key/{dtype}/{granularity}/{form}/pre={pre is not None}',x,
                      lambda:primitives.key_quant(x,**options)[0],lambda:ref.key_reference(x,**options,evidence=True))
    y=x.reshape(9,-1);scale=torch.linspace(.01,1,9,device='npu')
    for mode in ('saturation','requant','floor','batch'):
        check(f'quant/{dtype}/{mode}',y,lambda:primitives.activation_quant(y,scale,mode),lambda:ref.activation_reference(y,scale,mode,evidence=True))
    check(f'precision/{dtype}',y,lambda:generic.transform(y,generic.RECIPES['generic.activation.precision'],site='calibration'),lambda:ref.precision_reference(y,evidence=True))
    def output():
        s=scale.float().reshape(-1,1)/256
        return (torch.round(y.float()/torch.where(s==0,torch.ones_like(s),s)).clamp(-128,127)*s).to(y.dtype)
    check(f'output/{dtype}',y,output,lambda:ref.output_requant_reference(y,scale,evidence=True))
for maximum in (7,63,127,128):
    x=torch.arange(-128,128,dtype=torch.int16).clamp(-maximum,min(127,maximum)).to(torch.int8).repeat(4096).npu()
    check(f'precision/int8/max{maximum}',x,lambda:generic.transform(x,generic.RECIPES['generic.weight.precision'],site='calibration'),lambda:ref.precision_reference(x,evidence=True))
result=dict(status='PASSED' if all(r['status']=='PASSED' for r in records) else 'FAILED',model_loaded=False,
            product_changed=False,qualification_granted=False,cases=records)
pathlib.Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(status=result['status'],cases=len(records),failed=[r['name'] for r in records if r['status']!='PASSED'])))
