"""Model-free BF16 head-reduction arithmetic check on frozen installed B.3."""
import hashlib,json,pathlib,sys,time
import torch,torch_npu
from fault_injection.b3.matmul import reverse_head_row


def truncate(value):
    # BF16: retain sign and exponent, remove seven fraction bits.
    return torch.bitwise_and(value.contiguous().view(torch.int16),-128).view(torch.bfloat16)


def independent(x,w,bias=None):
    result=torch.zeros((1,w.shape[0]),dtype=torch.bfloat16,device=x.device)
    for part in range(31,-1,-1):
        left=part*x.shape[1]//32;right=(part+1)*x.shape[1]//32
        product=torch.mm(x[-1:,left:right],w[:,left:right].transpose(0,1))
        result=truncate(torch.add(result,truncate(product)))
    return result if bias is None else torch.add(result,bias)


def sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def main(output,large=False):
    path=pathlib.Path(output);path.parent.mkdir(parents=True,exist_ok=False)
    rows=[];start=time.monotonic();generator=torch.Generator().manual_seed(20261206)
    for rank in (0,1):
        torch.npu.set_device(rank)
        cases=[(w,64,l,1.) for w in (32,160,512,5120) for l in ('contiguous','strided')]
        if large:cases=[(5120,4096,'contiguous',1.),(5120,32768,'contiguous',.02),(5120,124160,'contiguous',.02)]
        for width,columns,layout,scale in cases:
                x=torch.randn((3,width),generator=generator).to(torch.bfloat16)
                raw=(torch.randn((columns,width*(2 if layout=='strided' else 1)),generator=generator)*scale).to(torch.bfloat16)
                w=raw[:,::2] if layout=='strided' else raw
                dx=x.npu();dw=raw.npu()[:,::2] if layout=='strided' else raw.npu()
                cpu=independent(x,w);actual=reverse_head_row(dx,dw);device=independent(dx,dw)
                rows.append(dict(rank=rank,width=width,columns=columns,scale=scale,layout=layout,cpu=sha(cpu),actual=sha(actual),device_reference=sha(device),cpu_matches=sha(cpu)==sha(actual),device_matches=sha(device)==sha(actual)))
                (path.parent/'partial.json').write_text(json.dumps(rows,indent=2))
                del dx,dw,actual,device
    document=dict(schema='b3.model_free_head_reference.v1',replacement_unchanged=True,oracle_reads_replacement=False,cases=rows,seconds=time.monotonic()-start)
    path.write_text(json.dumps(document,indent=2))
    print(json.dumps(dict(cases=len(rows),cpu_differ=sum(not x['cpu_matches'] for x in rows),independent_device_differ=sum(not x['device_matches'] for x in rows),seconds=document['seconds'])))


if __name__=='__main__':main(sys.argv[1],large='--large' in sys.argv[2:])
