"""Model-free cross-device arithmetic diagnosis, not an acceptance oracle."""
import hashlib,json,sys,time
from pathlib import Path
import torch
import torch_npu
from fault_injection.b3.primitives import activation_quant,key_quant


def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def comparison(cpu,npu):
    got=npu.detach().cpu();words={torch.float32:torch.int32,torch.float16:torch.int16,torch.bfloat16:torch.int16}
    diff=(cpu.view(words[cpu.dtype])!=got.view(words[cpu.dtype])) if cpu.dtype in words else cpu!=got
    indices=diff.nonzero();examples=[]
    for index in indices[:16]:
        idx=tuple(index.tolist());examples.append(dict(index=list(idx),cpu=float(cpu[idx]),npu=float(got[idx])))
    return dict(shape=list(cpu.shape),dtype=str(cpu.dtype),cpu_sha256=digest(cpu),npu_sha256=digest(got),
                different=int(diff.sum()),max_abs=float((cpu.float()-got.float()).abs().max()),examples=examples)


def quant_stages(x,scale,mode):
    s=scale.float().reshape(-1,1)
    if mode=='batch':s=x.float().abs().amax().expand(x.shape[0],1)/7
    elif mode=='saturation':s=s/256
    elif mode=='floor':s=s*64
    safe=torch.where(s==0,torch.ones_like(s),s)
    numerator=x.float()*256 if mode=='requant' else x.float()
    divided=numerator/safe
    rounded=torch.floor(divided) if mode=='floor' else torch.round(divided)
    clamped=rounded.clamp(-7,7) if mode=='batch' else rounded.clamp(-128,127)
    return dict(scale=s,numerator=numerator,division=divided,rounded=rounded,clamped=clamped,
                q=clamped.to(torch.int8),returned_scale=s.reshape(scale.shape).to(scale.dtype))


def key_stages(x,source,granularity,format):
    limit=7 if format=='integer' else 448
    maximum=source.float().abs().amax(dim=(-2,-1) if granularity=='token' else (-1,),keepdim=True)
    scale=maximum/limit/16;divided=x.float()/torch.where(scale==0,torch.ones_like(scale),scale)
    clamped=divided.clamp(-limit,limit);stages=dict(maximum=maximum,scale=scale,division=divided,clamped=clamped)
    if format=='integer':encoded=torch.round(clamped)
    else:
        magnitude=clamped.abs();log=torch.log2(magnitude.clamp_min(2.**-6));exponent=torch.floor(log)
        spacing=torch.pow(2.,exponent-3);rounded=(torch.round(magnitude/spacing)*spacing).clamp_max(448)
        coarse_log=torch.log2(rounded.clamp_min(2.**-6));coarse=torch.pow(2.,torch.floor(coarse_log)-1)
        encoded=torch.sign(clamped)*torch.floor(rounded/coarse)*coarse
        stages.update(log2=log,exponent=exponent,spacing=spacing,rounded=rounded,coarse_log2=coarse_log,coarse=coarse)
    stages.update(encoded=encoded,scaled=encoded*scale,result=(encoded*scale).to(x.dtype))
    return stages


def run(output):
    output=Path(output);output.mkdir(exist_ok=False);generator=torch.Generator().manual_seed(4242)
    rows=[];inputs={};started=time.monotonic()
    for device in ('npu:0','npu:1'):
        for count in (1,23):
            x=(torch.randn((count,3072),generator=generator)*3).to(torch.bfloat16);actual=x.to(device)
            # Both references use the exact same scale from the real quantizer.
            _,device_scale=torch_npu.npu_dynamic_quant(actual);scale=device_scale.cpu()
            for mode in ('saturation','requant','floor','batch'):
                key=f'{device}-{count}-{mode}';inputs[key]=dict(x=x,scale=scale)
                a=quant_stages(x,scale,mode);b=quant_stages(actual,device_scale,mode)
                cpuq,cpus=activation_quant(x,scale,mode);npuq,npus=activation_quant(actual,device_scale,mode)
                assert digest(a['q'])==digest(cpuq) and digest(b['q'])==digest(npuq)
                rows.append(dict(case=key,kind='activation',mode=mode,stages={k:comparison(a[k],b[k]) for k in a},
                                 output=comparison(cpuq,npuq),scale=comparison(cpus,npus)))
            x=(torch.randn((count,2,256),generator=generator)*3).to(torch.bfloat16);pre=x.mul(.75)
            actual=x.to(device);actual_pre=pre.to(device)
            for granularity in ('token','head'):
                for format in ('integer','floating'):
                    for phase in ('pre','post'):
                        key=f'{device}-{count}-{granularity}-{format}-{phase}';inputs[key]=dict(x=x,pre=pre)
                        a=key_stages(x,pre if phase=='pre' else x,granularity,format)
                        b=key_stages(actual,actual_pre if phase=='pre' else actual,granularity,format)
                        cpu,_=key_quant(x,granularity=granularity,format=format,pre_rope=pre if phase=='pre' else None)
                        npu,_=key_quant(actual,granularity=granularity,format=format,pre_rope=actual_pre if phase=='pre' else None)
                        assert digest(a['result'])==digest(cpu) and digest(b['result'])==digest(npu)
                        rows.append(dict(case=key,kind='key',stages={k:comparison(a[k],b[k]) for k in a},output=comparison(cpu,npu)))
    torch.save(inputs,output/'inputs.pt')
    report=dict(status='DIAGNOSTIC_COMPLETE',model_loaded=False,product_changed=False,qualification_granted=False,
        software=dict(torch=torch.__version__,torch_npu=torch_npu.__version__),seconds=time.monotonic()-started,
        inputs_sha256=hashlib.sha256((output/'inputs.pt').read_bytes()).hexdigest(),results=rows)
    (output/'result.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(cases=len(rows),different_cases=sum(r['output']['different']>0 for r in rows),seconds=report['seconds'])))


if __name__=='__main__':run(sys.argv[1])
