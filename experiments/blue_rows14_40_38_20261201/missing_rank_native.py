"""Missing-rank negative: FileStore rendezvous, live HCCL, bounded watchdog.

Both ranks establish the communicator once. Only rank0 enters the second
collective; rank1 deliberately stays alive without entering it. No TCPStore
failure is accepted as evidence for this test.
"""
import datetime,json,os,subprocess,sys,time
from pathlib import Path
ROOT=Path('/evidence')

def write(name,value):
    (ROOT/name).write_text(json.dumps(value,indent=2)+'\n')

def child(rank):
    import torch,torch_npu,torch.distributed as dist
    torch.npu.set_device(rank)
    dist.init_process_group('hccl',init_method='file:///evidence/missing-rank-store',rank=rank,world_size=2,timeout=datetime.timedelta(seconds=30))
    x=torch.ones(32,device='npu:'+str(rank),dtype=torch.bfloat16)
    dist.all_reduce(x);torch.npu.synchronize()
    assert torch.equal(x.cpu(),torch.full((32,),2.0))
    audit=ROOT/('hccl-'+str(os.getpid())+'.jsonl')
    orders=[json.loads(line).get('order',0) for line in audit.read_text().splitlines()]
    write('warm-rank'+str(rank)+'.json',dict(rank=rank,pid=os.getpid(),file_store=True,warm_collective_complete=True,native_last_order=max(orders)))
    deadline=time.monotonic()+30
    while not all((ROOT/('warm-rank'+str(r)+'.json')).is_file() for r in [0,1]):
        if time.monotonic()>deadline:raise RuntimeError('FILE_RENDEZVOUS_PEER_NOT_READY')
        time.sleep(.05)
    if rank==1:
        write('rank1-withheld.json',dict(rank=1,pid=os.getpid(),enters_target_collective=False))
        time.sleep(110);return
    while not (ROOT/'rank1-withheld.json').exists():time.sleep(.05)
    import ctypes
    lib=ctypes.CDLL(os.environ['BLUE_NATIVE_LIBRARY'],mode=os.RTLD_NOLOAD|os.RTLD_LOCAL)
    lib.blue_hccl_arm.argtypes=[ctypes.c_void_p,ctypes.c_uint64]
    assert lib.blue_hccl_arm(x.data_ptr(),x.numel())==0
    write('rank0-target-entry.json',dict(rank=0,pid=os.getpid(),phase='second_collective'))
    dist.all_reduce(x);torch.npu.synchronize()
    raise RuntimeError('MISSING_RANK_COLLECTIVE_UNEXPECTEDLY_COMPLETED')

def main():
    processes=[];report={'status':'STARTED','rendezvous':'FILE_STORE'}
    try:
        for rank in [0,1]:
            log=(ROOT/('missing-rank'+str(rank)+'.log')).open('w')
            processes.append(subprocess.Popen([sys.executable,__file__,str(rank)],stdout=log,stderr=subprocess.STDOUT))
        deadline=time.monotonic()+100
        while not (ROOT/'rank0-target-entry.json').exists():
            if any(p.poll() is not None for p in processes):raise RuntimeError('RANK_FAILED_BEFORE_TARGET_ENTRY')
            if time.monotonic()>deadline:raise RuntimeError('FILE_RENDEZVOUS_OR_WARMUP_TIMEOUT')
            time.sleep(.1)
        report['rank0_pid']=processes[0].pid;report['rank1_pid']=processes[1].pid
        try:report['rank0_exit']=processes[0].wait(timeout=45)
        except subprocess.TimeoutExpired:
            processes[0].kill();report.update(rank0_exit=processes[0].wait(),watchdog_fired=True,watchdog_seconds=45)
        audit=ROOT/('hccl-'+str(processes[0].pid)+'.jsonl')
        rows=[json.loads(s) for s in audit.read_text().splitlines()] if audit.exists() else []
        warm=json.loads((ROOT/'warm-rank0.json').read_text())
        report['actual_hccl_entry']=any(r.get('phase')=='entry' and r.get('order',0)>warm['native_last_order'] for r in rows)
        rank1_rows=[json.loads(s) for s in (ROOT/('hccl-'+str(processes[1].pid)+'.jsonl')).read_text().splitlines()]
        rank1_warm=json.loads((ROOT/'warm-rank1.json').read_text())
        report['native_quantized_before_hccl']=any(r.get('phase')=='quantized_before_real_hccl' and r.get('order',0)>warm['native_last_order'] for r in rows)
        report['rank1_did_not_enter']=not any(r.get('order',0)>rank1_warm['native_last_order'] for r in rank1_rows)
        report['rank1_withheld']=json.loads((ROOT/'rank1-withheld.json').read_text())
        report['warmups']=[json.loads((ROOT/('warm-rank'+str(r)+'.json')).read_text()) for r in [0,1]]
        log=(ROOT/'missing-rank0.log').read_text(errors='replace')
        report['unexpected_completion']='MISSING_RANK_COLLECTIVE_UNEXPECTEDLY_COMPLETED' in log
        report['status']='PASSED' if report['rank0_exit']!=0 and report['actual_hccl_entry'] and report['rank1_did_not_enter'] and report['native_quantized_before_hccl'] and not report['unexpected_completion'] else 'FAILED'
        assert report['status']=='PASSED',report
    except BaseException as error:report.update(status='FAILED',error=repr(error));raise
    finally:
        for p in processes:
            if p.poll() is None:p.kill()
            p.wait()
        report['all_children_reaped']=all(p.poll() is not None for p in processes)
        write('report.json',report)

if __name__=='__main__':
    if len(sys.argv)==2:child(int(sys.argv[1]))
    else:main()
