"""C3 trace with an explicit saved-forward budget; common product trace unchanged."""
from demo_probe import fingerprint
from tensor_evidence import save_raw

class AliasTrace:
 def __init__(self,worker,stage,max_tokens,steps):
  self.worker=worker;self.obj=worker.model_runner;self.rows=[];self.tensor_files=[]
  self.present='execute_model' in vars(self.obj);self.saved=vars(self.obj).get('execute_model');original=self.obj.execute_model
  def execute(*args,**kwargs):
   result=original(*args,**kwargs)
   observer=getattr(worker,'_demo_statistics',None)
   if observer is not None:observer.after_execute()
   state=getattr(self.obj,'execute_model_state',None)
   if state is not None and state.logits is not None:
    index=len(self.rows);row={}
    for name,tensor in [('hidden',state.sample_hidden_states),('full_hidden',state.hidden_states),('logits',state.logits)]:
     def sink(raw,fp,_name=name):
      self.tensor_files.append(save_raw('/evidence',worker.rank,stage,0,'prefill' if index==0 else 'decode'+str(index),_name,raw,fp))
     row[name]=fingerprint(tensor,sink if index<steps and not stage.startswith('warmup') else None)
    self.rows.append(row)
   return result
  self.wrapper=execute;self.obj.execute_model=execute
 def stop(self):
  assert vars(self.obj).get('execute_model') is self.wrapper,'TRACE_OWNER_CHANGED'
  if self.present:self.obj.execute_model=self.saved
  else:del self.obj.execute_model
  return dict(rank=self.worker.rank,steps=self.rows,tensor_files=self.tensor_files,restored=True,writes=[],first_observed_nan=None,first_observed_inf=None)
