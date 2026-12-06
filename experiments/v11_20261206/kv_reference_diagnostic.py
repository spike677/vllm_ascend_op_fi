"""Device math diagnostic before model loading; no injection or guard changes."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import torch_npu
from fault_injection.b3.primitives import key_quant


def digest(t):return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def stages(value,granularity,format,pre=None):
    source=value if pre is None else pre;limit=7 if format=='integer' else 448
    scale=source.float().abs().amax(dim=(-2,-1) if granularity=='token' else (-1,),keepdim=True)/limit/16
    divided=value.float()/torch.where(scale==0,torch.ones_like(scale),scale)
    return dict(scale=scale,divided=divided,clamped=divided.clamp(-limit,limit))


def run(output):
    generator=torch.Generator(device='cpu');generator.manual_seed(42);results=[];started=time.monotonic()
    for device in ('npu:0','npu:1'):
        for rows in (1,23):
            cpu=(torch.randn((rows,2,256),generator=generator)*3).to(torch.bfloat16)
            pre=cpu.mul(0.75);actual=cpu.to(device);actual_pre=pre.to(device)
            for granularity in ('token','head'):
                for format in ('integer','floating'):
                    for phase in ('post','pre'):
                        kw=dict(granularity=granularity,format=format)
                        reference,_=key_quant(cpu,**kw,pre_rope=pre if phase=='pre' else None)
                        observed,_=key_quant(actual,**kw,pre_rope=actual_pre if phase=='pre' else None)
                        got=observed.cpu();different=(reference.view(torch.int16)!=got.view(torch.int16));indices=different.nonzero()
                        first=[]
                        for index in indices[:4]:
                            key=tuple(index.tolist());first.append(dict(index=list(key),input=float(cpu[key]),cpu=float(reference[key]),npu=float(got[key])))
                        a=stages(cpu,granularity,format,pre if phase=='pre' else None);b=stages(actual,granularity,format,actual_pre if phase=='pre' else None)
                        intermediates={k:dict(cpu_sha256=digest(a[k]),npu_sha256=digest(b[k]),different=int((a[k]!=b[k].cpu()).sum()),max_abs=float((a[k]-b[k].cpu()).abs().max())) for k in a}
                        results.append(dict(device=device,rows=rows,granularity=granularity,format=format,scale_source=phase,input_sha256=digest(cpu),reference_sha256=digest(reference),actual_sha256=digest(got),different=int(different.sum()),examples=first,intermediates=intermediates))
    report=dict(status='DIAGNOSTIC_COMPLETE',synthetic_inputs=True,seed=42,product_changed=False,qualification_granted=False,seconds=time.monotonic()-started,results=results)
    Path(output).write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(status=report['status'],cases=len(results),different_cases=sum(r['different']>0 for r in results),seconds=report['seconds'])))


if __name__=='__main__':run(sys.argv[1])
