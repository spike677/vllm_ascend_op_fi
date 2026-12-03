import os,json,torch,torch_npu
import torch.distributed as dist
from pathlib import Path
rank=int(os.environ['LOCAL_RANK']);torch.npu.set_device(rank)
dist.init_process_group('hccl');x=torch.tensor([rank+1.],device='npu');dist.all_reduce(x);torch.npu.synchronize();assert x.item()==3
Path('/evidence/hccl-rank'+str(rank)+'.json').write_text(json.dumps(dict(rank=rank,world=dist.get_world_size(),sum=x.item(),passed=True)))
dist.destroy_process_group()
