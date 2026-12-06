"""Small no-model device/reference and CPU-float64 stage comparison."""
import hashlib,json,pathlib,sys
import torch,torch_npu
sys.path.insert(0,'/candidate')
from fault_injection.b3.generic import transform,RECIPES
from reference_candidate import precision_reference
from semantic_quantization_review import review


def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


torch.npu.set_device(0);records=[]
for maximum in (7,63,127,128):
    host=torch.arange(-128,128,dtype=torch.int16).clamp(-maximum,min(127,maximum)).to(torch.int8).repeat(4096)
    x=host.npu();production=transform(x,RECIPES['generic.weight.precision'],site='diagnostic')
    independent=precision_reference(x)
    scale=x.float().abs().amax()/7
    normalized=x.float()/torch.where(scale==0,torch.ones_like(scale),scale)
    code=normalized.round().clamp(-7,7)
    semantic=review(host,ideal_scale=host.double().abs().amax()/7,device_scale=scale,
                    device_normalized=normalized,device_code=code,lo=-7,hi=7)
    records.append(dict(maximum=maximum,input_sha256=sha(host),production=sha(production),
                        reference=sha(independent),byte_equal=sha(production)==sha(independent),semantic=semantic))
result=dict(status='PASSED' if all(r['byte_equal'] and r['semantic']['status']=='SEMANTIC_SCOPE_PASSED' for r in records) else 'FAILED',
            model_loaded=False,product_changed=False,cases=records,
            scope='generic.weight.precision INT8 no-model calibration; final c23 live input review still required')
path=pathlib.Path(sys.argv[1]);path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
