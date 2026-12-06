"""Synthetic dtype/layout/outlier/rounding boundaries; no model or product edit."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import torch_npu
from fault_injection.b3.primitives import activation_quant


def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def run(output):
    out=Path(output);out.mkdir(exist_ok=False);g=torch.Generator().manual_seed(426);results=[];saved={};start=time.monotonic()
    # Actual aclnnDynamicQuantV2 accepts BF16/FP16; FP32 is explicitly rejected.
    for dtype in (torch.bfloat16,torch.float16):
        for width in (3072,5120,8704):
            raw=torch.randn((23,width),generator=g)
            for distribution in ('normal','outlier','wide'):
                x=raw.clone()
                if distribution=='outlier':x[:,-1]=128
                if distribution=='wide':x=x*torch.pow(2.,torch.randint(-20,12,x.shape,generator=g).float())
                x=x.to(dtype)
                for layout in ('contiguous','strided'):
                    if layout=='strided':x=x.t().contiguous().t()
                    device=x.to('npu:0');_,s=torch_npu.npu_dynamic_quant(device);cpu_s=s.cpu()
                    for mode in ('saturation','requant','floor','batch'):
                        a,sa=activation_quant(x,cpu_s,mode);b,sb=activation_quant(device,s,mode);got=b.cpu();diff=(a!=got);indices=diff.nonzero()
                        scale_diff=int((sa.view(torch.int32)!=sb.cpu().view(torch.int32)).sum()) if sa.dtype==torch.float32 else int((sa!=sb.cpu()).sum())
                        case=f'{dtype}-{width}-{distribution}-{layout}-{mode}';examples=[]
                        if len(indices):
                            if len(saved)<8:saved[case]=dict(x=x,scale=cpu_s,cpu=a,npu=got)
                            for index in indices[:16]:
                                row,col=index.tolist();divisor=cpu_s[row].float()
                                if mode=='saturation':divisor=divisor/256
                                elif mode=='floor':divisor=divisor*64
                                elif mode=='batch':divisor=x.float().abs().amax()/7
                                numerator=x[row,col].float()*(256 if mode=='requant' else 1)
                                cp=float(numerator/divisor) if divisor else float(numerator)
                                dp=float((device[row,col].float()*(256 if mode=='requant' else 1))/(divisor.to(device.device) if divisor else torch.ones((),device=device.device)))
                                examples.append(dict(index=[row,col],input=float(x[row,col]),scale=float(cpu_s[row]),cpu_division=cp,npu_division=dp,cpu=int(a[row,col]),npu=int(got[row,col])))
                        results.append(dict(case=case,dtype=str(dtype),width=width,distribution=distribution,layout=layout,mode=mode,
                            source_shape=list(x.shape),source_stride=list(x.stride()),input_sha256=digest(x),scale_sha256=digest(cpu_s),
                            different=int(diff.sum()),scale_different=scale_diff,cpu_sha256=digest(a),npu_sha256=digest(b),examples=examples))
                        (out/'partial.json').write_text(json.dumps(dict(results=results),indent=2)+'\n')
    torch.save(saved,out/'failed-inputs.pt')
    report=dict(status='DIAGNOSTIC_COMPLETE',model_loaded=False,product_changed=False,seconds=time.monotonic()-start,
                cases=len(results),different_cases=sum(x['different']>0 for x in results),results=results,
                failed_inputs_sha256=hashlib.sha256((out/'failed-inputs.pt').read_bytes()).hexdigest())
    (out/'result.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='results'}))


if __name__=='__main__':run(sys.argv[1])
