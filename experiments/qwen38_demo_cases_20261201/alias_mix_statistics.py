"""C3-only multi-step observation; reductions use CPU copies, never model writes."""
import mix_statistics as base

class DecodeGate:
 def __init__(self,steps):
  assert 3<=steps<=32
  self.steps=steps;self.seen=set()
 def __call__(self,ids,counts,computed,lengths,seen_prefill,seen_decode):
  if base.prefill_gate(ids,counts,computed,lengths,seen_prefill):return 'prefill'
  offsets=[int(n)-int(l)+1 for n,l in zip(computed,lengths)]
  if all(n>=self.steps for n in offsets):return None
  if len(set(offsets))!=1 or offsets[0]<1 or any(n!=1 for n in counts):raise RuntimeError('UNALIGNED_DECODE_BATCH')
  if any(i not in seen_prefill for i in ids):raise RuntimeError('DECODE_WITHOUT_PREFILL')
  keys={(i,offsets[0]) for i in ids}
  if self.seen & keys:raise RuntimeError('DUPLICATE_DECODE')
  self.seen.update(keys)
  return 'decode'+str(offsets[0])

class CpuStatistics:
 def __init__(self,cls,is_private):
  self.cls=cls;self.original=cls.get_stat_info;self.copies=0
  def observed(processor,data,*args,**kwargs):
   if data.device.type=='npu' and not is_private(data):
    data=data.detach().to(device='cpu',non_blocking=False)
    self.copies+=1
   return self.original(processor,data,*args,**kwargs)
  self.wrapper=observed;cls.get_stat_info=observed
 def close(self):
  assert self.cls.get_stat_info is self.wrapper,'CPU_STATISTICS_OWNER_CHANGED'
  self.cls.get_stat_info=self.original

class AliasMixStatistics(base.MixStatistics):
 def __init__(self,worker,steps):
  super().__init__(worker,'alias')
  import torch_npu
  from msprobe.core.dump.data_dump.data_processor.pytorch_processor import PytorchDataProcessor
  self.cpu=CpuStatistics(PytorchDataProcessor,lambda t:torch_npu.get_npu_format(t)==torch_npu.Format.FRACTAL_NZ)
  self.original_gate=base.capture_gate;self.gate=DecodeGate(steps);base.capture_gate=self.gate
 def arm(self,stage):
  self.gate.seen.clear()
  super().arm(stage)
 def disarm(self):
  result=super().disarm()
  result.update(statistics_backend='CPU copies with original msprobe torch reductions; private NZ skip preserved',cpu_copies=self.cpu.copies)
  return result
 def close_research_observer(self):
  result=super().close_research_observer()
  self.cpu.close()
  assert base.capture_gate is self.gate,'CAPTURE_GATE_OWNER_CHANGED'
  base.capture_gate=self.original_gate
  result['cpu_statistics_restored']=True
  return result
