"""Plain-only, supervised two-card check. No plugin, model weights or injection."""
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile


def require(cond, code):
    if not cond:
        raise RuntimeError(code)


def tensors(torch, rank):
    # Small integers keep products and their partial sums exact in both formats.
    i=torch.arange(128*64,dtype=torch.int32).view(128,64)
    j=torch.arange(64*128,dtype=torch.int32).view(64,128)
    a=((i*7+rank+1)%3-1).float()
    b=((j*11+2*rank+1)%5-2).float()
    return a,b,a@b


def signature(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def worker(rank, rendezvous):
    import torch
    import torch_npu
    import torch.distributed as dist
    require(torch.npu.device_count()==2, 'EXPECTED_TWO_NPUS')
    torch.npu.set_device(rank)
    dist.init_process_group(backend='hccl', init_method=rendezvous, world_size=2,
                            rank=rank, timeout=timedelta(seconds=90))
    try:
        a,b,ref=tensors(torch,rank)
        expect=ref+tensors(torch,1-rank)[2]
        checks=[]
        for dtype in (torch.bfloat16,torch.float32):
            for step in range(3):
                y=a.to(device=f'npu:{rank}',dtype=dtype)@b.to(device=f'npu:{rank}',dtype=dtype)
                local=y.cpu().float()
                dist.all_reduce(y,op=dist.ReduceOp.SUM)
                torch.npu.synchronize()
                total=y.cpu().float()
                checks.append(dict(dtype=str(dtype),step=step,local=signature(local),total=signature(total),
                                   matrix_equal=torch.equal(local,ref),sum_equal=torch.equal(total,expect)))
        log=dict(rank=rank,device=torch.npu.current_device(),backend=str(dist.get_backend()),checks=checks,
                 torch=str(torch.__version__),npu=str(torch_npu.__version__),qualification_granted=False)
        with open(f'/evidence/health-{rank}.json','x') as out:
            json.dump(log,out,sort_keys=True)
        require(all(c['matrix_equal'] and c['sum_equal'] for c in checks),'DEVICE_NUMERICS')
    finally:
        dist.destroy_process_group()


def main():
    import torch
    import torch_npu
    require(not any(k in os.environ for k in ('DCAT_SERVICE_ENABLED','DCAT_SERVICE_SOCKET',
            'DCAT_SERVICE_MEASURE','DCAT_SERVICE_TRIAL_FILE')), 'CONTROL_ENV')
    require(json.loads(Path('/trial/profile.json').read_bytes())==
            dict(model='v41',operation='multi-plain'),'PLAIN_ONLY')
    results=[tensors(torch,i)[2] for i in (0,1)]
    require(not torch.equal(*results) and (sum(results).abs().max()<=256).item(),'REFERENCE')
    if sys.argv[1:]==['--imports']:
        require(not Path('/dev/davinci_manager').exists(),'DEVICE_IN_IMPORTS')
        return
    require(sys.argv[1:]==['--offline'] and
            {f.name for f in Path('/dev').glob('davinci[0-9]*')}=={'davinci2','davinci5'},'DEVICES')
    with tempfile.TemporaryDirectory() as folder:
        url=(Path(folder)/'hccl-store').as_uri()
        torch.multiprocessing.spawn(worker,args=(url,),nprocs=2,join=True)


if __name__=='__main__':
    main()
