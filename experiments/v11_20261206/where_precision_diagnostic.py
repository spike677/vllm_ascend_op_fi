"""No-model arithmetic/bit-pattern probes against the frozen candidate."""
import hashlib,json,pathlib,sys
import torch,torch_npu
sys.path.insert(0,'/candidate')
from fault_injection.b3.generic import transform,RECIPES


def sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def compare(left,right):
    left=left.cpu().contiguous();right=right.cpu().contiguous()
    a,b=left.reshape(-1).view(torch.uint8),right.reshape(-1).view(torch.uint8)
    return dict(equal=sha(left)==sha(right),left_sha=sha(left),right_sha=sha(right),
                unequal_bytes=int((a!=b).sum()),shape=list(left.shape),dtype=str(left.dtype))


torch.npu.set_device(0)
out=pathlib.Path(sys.argv[1]);out.mkdir(exist_ok=False)
records=[]
for dtype in (torch.bfloat16,torch.float16):
    raw=torch.arange(-32768,32768,dtype=torch.int32).to(torch.int16)
    value=raw.view(dtype).npu();other=torch.ones_like(value)
    actual=torch.where(torch.tensor(True,device='npu'),value,other)
    different=actual.view(torch.int16).cpu()!=raw
    ids=torch.nonzero(different).flatten()[:32]
    record=compare(value,actual)
    record.update(test='where_true_all_16bit_patterns',changed_input_bits=raw[ids].tolist(),
                  changed_output_bits=actual.view(torch.int16).cpu()[ids].tolist(),
                  all_changed_are_nonfinite=bool((~torch.isfinite(raw.view(dtype))[different]).all()))
    records.append(record)
for maximum in (7,63,127,128):
    x=torch.arange(-128,128,dtype=torch.int16).clamp(-maximum,min(127,maximum)).to(torch.int8).repeat(4096)
    recipe=RECIPES['generic.weight.precision']
    a=transform(x,recipe,site='diagnostic');b=transform(x.npu(),recipe,site='diagnostic')
    record=compare(a,b);bad=torch.nonzero(a!=b.cpu()).flatten()[:16]
    record.update(test='int8_weight_precision',maximum=maximum,inputs=x[bad].tolist(),cpu=a[bad].tolist(),npu=b.cpu()[bad].tolist())
    records.append(record)
result=dict(model_loaded=False,product_changed=False,npu_device=0,records=records)
(out/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
