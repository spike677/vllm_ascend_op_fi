"""Run on a single isolated CPU host. No NPU, HCCL or model impersonation."""
from datetime import timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

# A portable Windows Python may keep the MSVC runtime outside its prefix.
if os.name == 'nt' and os.environ.get('DCAT_TEST_DLL_DIR'):
    _runtime = os.add_dll_directory(os.environ['DCAT_TEST_DLL_DIR'])


def exercise(rank, total, store):
    import torch
    import torch.distributed as dist
    from fault_injection.b3.service_tp_operand import decide

    dist.init_process_group(backend='gloo',init_method=store,rank=rank,
                            world_size=total,timeout=timedelta(seconds=25))
    try:
        host = dist.new_group(list(range(total)),backend='gloo',timeout=timedelta(seconds=15))
        tp = SimpleNamespace(cpu_group=host, ranks=list(range(total)),
                             world_size=total, rank_in_group=rank)
        original = torch.tensor([[127., 2.5, .25, -.5]],dtype=torch.bfloat16) * 2**rank
        if rank == total - 1:
            original.zero_()
        before = original.clone()
        expected = torch.tensor([[127., 2., 0., 0.]]) * (2**(total-1)-1)
        calls = 0
        for step in range(1,5):
            source = original.clone()
            if rank == total-1 and step==3:
                source.fill_(torch.nan)
            item, failure = decide(source,tp,'isolated/cpu/v1',step,1,4,
                                   step != 2 or rank != total-1)
            if step in (2,3):
                if item is not None or not failure:
                    raise AssertionError('missing refusal')
                continue
            if item is None or failure:
                raise AssertionError('group did not recover')
            operand = item.tensor.float()
            dist.all_reduce(operand,op=dist.ReduceOp.SUM,group=host)
            if not torch.equal(operand,expected):
                raise AssertionError('wrong rank-local scale or reduction')
            item.verify_source(source)
            calls += 1
        if calls != 2 or not torch.equal(original,before):
            raise AssertionError('unexpected submission or source changed')
        if rank == 0:
            print(json.dumps(dict(cpu=True,members=tp.ranks,confirmed=calls,refused=2,
                                  native=False,devices_used=False,qualification_granted=False)))
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    import sys
    from torch.multiprocessing import spawn
    width = int(sys.argv[1])
    if width not in (2,8):
        raise ValueError('CPU_TP_WIDTH')
    if os.name=='posix':
        os.environ['GLOO_SOCKET_IFNAME']='lo'
    with TemporaryDirectory() as work:
        spawn(exercise,args=(width,(Path(work)/'rendezvous').resolve().as_uri()),nprocs=width,join=True)
