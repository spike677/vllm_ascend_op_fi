"""Unwired-reference probe on saved diagnostic inputs; does not change c22."""
import hashlib,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch_npu
from fault_injection.b3.primitives import key_quant,activation_quant
from device_reference_candidate import key_reference,activation_reference


def sha(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def run(root,output):
    root=Path(root);out=Path(output);assert not out.exists();records=[];started=time.monotonic()
    key_inputs=torch.load(root/'model-free-math/results/inputs.pt',map_location='cpu',weights_only=True)
    for case,sample in key_inputs.items():
        device='npu:'+case.split('-')[0].split(':')[1];value=sample['x'].to(device)
        if 'pre' in sample:
            _,_,granularity,format,phase=case.split('-');kw=dict(granularity=granularity,format=format,pre_rope=sample['pre'].to(device) if phase=='pre' else None)
            observed,_=key_quant(value,**kw);reference=key_reference(value,**kw)
            same=sha(observed)==sha(reference)
        else:
            mode=case.split('-')[-1];scale=sample['scale'].to(device)
            observed,s=activation_quant(value,scale,mode);reference,t=activation_reference(value,scale,mode)
            same=sha(observed)==sha(reference) and sha(s)==sha(t)
        records.append(dict(case=case,matched=same,actual_sha256=sha(observed),reference_sha256=sha(reference)))
    failed=torch.load(root/'model-free-quant-boundary-r2/results/failed-inputs.pt',map_location='cpu',weights_only=True)
    for case,sample in failed.items():
        for device in ('npu:0','npu:1'):
            mode=case.split('-')[-1];x=sample['x'].to(device);s=sample['scale'].to(device)
            observed,scale=activation_quant(x,s,mode);reference,ref_scale=activation_reference(x,s,mode)
            records.append(dict(case=case,device=device,matched=sha(observed)==sha(reference) and sha(scale)==sha(ref_scale),actual_sha256=sha(observed),reference_sha256=sha(reference)))
    # Known ties from the boundary test, including BF16, with explicit inputs.
    for dtype in (torch.bfloat16,torch.float16):
        for device in ('npu:0','npu:1'):
            x=torch.tensor([[-13.1875,6752]],dtype=dtype,device=device);_,s=torch_npu.npu_dynamic_quant(x)
            for mode in ('saturation','requant'):
                actual,_=activation_quant(x,s,mode);reference,_=activation_reference(x,s,mode);cpu,_=activation_quant(x.cpu(),s.cpu(),mode)
                records.append(dict(case='explicit-half-'+str(dtype)+'-'+mode,device=device,matched=sha(actual)==sha(reference),cpu=cpu.tolist(),actual=actual.cpu().tolist(),reference=reference.cpu().tolist()))
    report=dict(status='PASSED' if all(r['matched'] for r in records) else 'FAILED',cases=len(records),seconds=time.monotonic()-started,
        actual_product='unchanged frozen c22',reference_not_wired=True,tolerance_used=False,results=records)
    out.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='results'}))


if __name__=='__main__':run(sys.argv[1],sys.argv[2])
