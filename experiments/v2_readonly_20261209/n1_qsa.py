"""Observe the installed QSA selector boundary without replacing its calculation."""
from n1_probe import BoundaryCapture


class QSASelectionCapture(BoundaryCapture):
    def install(self):
        self.used_files=0
        self.frame=1
        self.targets=[]
        for name,module in self.runner.model.named_modules():
            if not name.endswith('.self_attn.indexer') or not callable(getattr(module,'_select',None)):
                continue
            self.targets.append(name)
            def wrapper(original,n=name,m=module):
                def call(query,metadata,out,*args,**kwargs):
                    fields={k:getattr(metadata,k,None) for k in (
                        'seq_lens','query_start_loc','logical_positions','token_to_req',
                        'qsa_compressed_lengths','qsa_residual_lengths')}
                    self.capture('qsa_input',n,dict(query=query,metadata=fields),
                        num_actual_tokens=int(metadata.num_actual_tokens),
                        token_topk=int(m.token_topk),compress_ratio=int(m.compress_ratio),
                        skip_topk=bool(m.skip_topk))
                    result=original(query,metadata,out,*args,**kwargs)
                    self.capture('qsa_output',n,result)
                    return result
                return call
            self.pin(module,'_select',wrapper)
        if not self.targets:raise ValueError('N1_QSA_SELECTOR_NOT_FOUND')
