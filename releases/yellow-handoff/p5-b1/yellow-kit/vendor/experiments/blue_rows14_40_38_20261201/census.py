"""Read-only real-model KV and TP communication census. No qualification grant."""
import hashlib,inspect,json,os,sys,traceback
from pathlib import Path

def source(obj):
 try:
  f=inspect.getsourcefile(obj);return dict(file=f,sha256=hashlib.sha256(Path(f).read_bytes()).hexdigest(),source=inspect.getsource(obj))
 except (TypeError,OSError):return dict(type=str(type(obj)),source=None)

def rpc(worker,action):
 import torch
 from vllm.distributed import get_tp_group
 from torch.utils._python_dispatch import TorchDispatchMode
 from fault_injection.engines.region_lease import identity
 def desc(t):
  if not isinstance(t,torch.Tensor):return None
  return dict(shape=list(t.shape),stride=list(t.stride()),storage_offset=t.storage_offset(),dtype=str(t.dtype),device=str(t.device),data_ptr=t.data_ptr(),storage_ptr=t.untyped_storage().data_ptr(),storage_bytes=t.untyped_storage().nbytes(),bytes=t.numel()*t.element_size(),contiguous=t.is_contiguous())
 if action=='start':
  runner=worker.model_runner;group=get_tp_group();comm=group.device_communicator
  state=dict(rank=worker.rank,pid=os.getpid(),modules={},schedules=[],communication={},operators={},sources={},library_maps=[],region_layout_checks=[])
  patches=[];current={'step':-1};sites=[]
  def profile(frame,event,arg):
   if event!='call':return
   name=frame.f_code.co_name;file=frame.f_code.co_filename
   if ('all_reduce' not in name.lower() and 'allreduce' not in name.lower()) or not any(x in file for x in ('vllm','torch_npu','distributed')):return
   key=file+':'+str(frame.f_code.co_firstlineno)+':'+name
   entry=state['communication'].setdefault(key,dict(calls=0,file=file,line=frame.f_code.co_firstlineno,function=name,samples=[]));entry['calls']+=1
   if len(entry['samples'])<2:
    tensors={k:desc(v) for k,v in frame.f_locals.items() if isinstance(v,torch.Tensor)}
    entry['samples'].append(dict(step=current['step'],tensors=tensors,stack=[dict(file=x.filename,line=x.lineno,function=x.function) for x in inspect.getouterframes(frame,context=0)[:10]]))
  for obj in (group.all_reduce,group._all_reduce_out_place,comm.all_reduce):state['sources'][str(obj)]=source(obj)
  state['group']=dict(ranks=group.ranks,rank_in_group=group.rank_in_group,world_size=group.world_size,communicator=type(comm).__module__+'.'+type(comm).__qualname__)
  for name,module in runner.model.named_modules():
   impl=getattr(module,'impl',None)
   if type(impl).__name__!='AscendAttentionBackendImpl':continue
   sites.append((name,impl));state['modules'][name]=dict(implementation=source(type(impl)),writers=[],readers=[])
   for method in ('reshape_and_cache','do_kv_cache_update','forward_impl'):
    if method in vars(impl):raise RuntimeError('CENSUS_FOREIGN_WRAPPER:'+method)
    original=getattr(impl,method);sig=inspect.signature(original)
    def wrapped(*args,_name=name,_impl=impl,_method=method,_original=original,_sig=sig,**kwargs):
     bound=_sig.bind(*args,**kwargs).arguments;entry=state['modules'][_name]
     if _method!='forward_impl':
      out=_original(*args,**kwargs)
      if len(entry['writers'])<3:
       metadata=bound.get('attn_metadata');slot=bound.get('slot_mapping') if metadata is None else getattr(metadata,'slot_mapping',None)
       key=getattr(_impl,'key_cache',None);value=getattr(_impl,'value_cache',None)
       row=dict(step=current['step'],method=_method,key=desc(key),value=desc(value),kv_separate=isinstance(key,torch.Tensor) and isinstance(value,torch.Tensor) and key.data_ptr()!=value.data_ptr(),slot_mapping=slot.detach().cpu().tolist() if isinstance(slot,torch.Tensor) else None,arguments={k:desc(v) for k,v in bound.items() if isinstance(v,torch.Tensor)})
       if isinstance(key,torch.Tensor) and key.ndim==4:
        row['block_size']=key.shape[1];row['bytes_per_slot']=key[0,0].numel()*key.element_size()
        for label,cache in [('K',key),('V',value)]:
         if isinstance(cache,torch.Tensor):
          view=cache[0,:9];identity(view)
          state['region_layout_checks'].append(dict(layer=_name,kind=label,slice=desc(view),layout_valid=True,below_4GiB=view.numel()*view.element_size()<4*1024**3,admission='LAYOUT_ONLY_NO_PAGE_OWNERSHIP_OR_WRITE'))
       entry['writers'].append(row)
      return out
     class Read(TorchDispatchMode):
      def __torch_dispatch__(self,func,types,args=(),kwargs=None):
       kwargs=kwargs or {};op=func._schema.name
       if any(x in op for x in ('fused_infer_attention','paged_attention','scatter_pa_kv')):
        state['operators'][op]=state['operators'].get(op,0)+1
        if len(entry['readers'])<3:
         a={k.name:v for k,v in zip(func._schema.arguments,args)};a.update(kwargs);record=dict(step=current['step'],operator=op,arguments={})
         for k,v in a.items():
          if isinstance(v,torch.Tensor):record['arguments'][k]=dict(tensor=desc(v),values=v.detach().cpu().tolist() if k in ('block_table','actual_seq_lengths_kv','actual_seq_lengths','slot_mapping') and v.numel()<4096 else None)
          elif isinstance(v,(list,tuple)):
           record['arguments'][k]=[desc(x) if isinstance(x,torch.Tensor) else x for x in v]
          elif isinstance(v,(int,float,str,bool)) or v is None:record['arguments'][k]=v
         entry['readers'].append(record)
       return func(*args,**kwargs)
     with Read():return _original(*args,**kwargs)
    setattr(impl,method,wrapped);patches.append((impl,method,wrapped))
  assert len(sites)==16,len(sites)
  if 'execute_model' in vars(runner):raise RuntimeError('CENSUS_RUNNER_WRAPPED')
  original=runner.execute_model
  def execute(scheduler,*args,**kwargs):
   current['step']+=1;state['schedules'].append(dict(step=current['step'],requests=dict(scheduler.num_scheduled_tokens)))
   if sys.getprofile() is not None:raise RuntimeError('CENSUS_EXISTING_PROFILE')
   sys.setprofile(profile)
   try:return original(scheduler,*args,**kwargs)
   finally:sys.setprofile(None)
  runner.execute_model=execute;patches.append((runner,'execute_model',execute));worker._rows_census=(state,patches)
  return dict(rank=worker.rank,pid=os.getpid(),sites=len(sites))
 if action=='stop':
  state,patches=worker._rows_census
  for obj,name,wrapper in reversed(patches):
   assert vars(obj).get(name) is wrapper,'CENSUS_OWNER_CHANGED';delattr(obj,name)
  torch.npu.synchronize()
  state['library_maps']=sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines() if any(s in line for s in ('libhccl','libtorch_npu')) and '/' in line})
  state['library_sha256']={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in state['library_maps'] if Path(p).is_file()}
  state['hooks_removed']=True;del worker._rows_census;return state
 raise ValueError('CENSUS_ACTION_UNKNOWN')

def main():
 from vllm import LLM,SamplingParams
 report=dict(status='STARTED',purpose='READ_ONLY_CENSUS_NOT_ACCEPTANCE',qualification_granted=False)
 path=Path('/evidence/report.json');llm=None
 try:
  llm=LLM(model='/model',dtype='bfloat16',quantization='ascend',tensor_parallel_size=2,distributed_executor_backend='mp',enforce_eager=True,enable_prefix_caching=False,async_scheduling=False,enable_chunked_prefill=True,max_model_len=1024,max_num_batched_tokens=1024,max_num_seqs=1,block_size=128,gpu_memory_utilization=.8,seed=42,trust_remote_code=True,limit_mm_per_prompt={'image':0,'video':0})
  report['start']=llm.collective_rpc(rpc,args=('start',))
  prompt='Read these numbers: '+', '.join(str(x) for x in range(1,90))+'. Explain why adding two even numbers gives an even number.'
  report['prompt']=prompt;report['outputs']=[]
  for unused in range(2):
   result=llm.generate([prompt],SamplingParams(temperature=0,seed=42,max_tokens=16,min_tokens=16,ignore_eos=True,logprobs=20),use_tqdm=False)
   report['outputs'].append([dict(request_id=x.request_id,prompt_tokens=len(x.prompt_token_ids),text=x.outputs[0].text,token_ids=list(x.outputs[0].token_ids)) for x in result])
  report['ranks']=llm.collective_rpc(rpc,args=('stop',));report['status']='CENSUS_COMPLETE_NOT_ACCEPTANCE'
 except BaseException:report.update(status='FAILED',error=traceback.format_exc());raise
 finally:
  path.write_text(json.dumps(report,indent=2)+'\n')
  if llm is not None:llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
