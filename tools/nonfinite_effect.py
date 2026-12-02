"""Strict JSON evidence for approved nonfinite logits, never fake probabilities."""
def counts(tensor):
    import torch
    return dict(nan=int(torch.isnan(tensor).sum().item()),
        posinf=int(torch.isposinf(tensor).sum().item()),
        neginf=int(torch.isneginf(tensor).sum().item()), elements=tensor.numel())


def validate(rows, *, ranks, steps, require_nonfinite=True):
    if sorted(r.get('rank') for r in rows)!=list(range(ranks)):
        raise ValueError('NONFINITE_EXACT_RANKS_REQUIRED')
    total=0
    for row in rows:
        logits=row.get('logits',[])
        if len(logits)!=steps:raise ValueError('NONFINITE_ALL_STEPS_REQUIRED')
        for step in logits:
            if len(step)!=1:raise ValueError('NONFINITE_LOGITS_TENSOR_AMBIGUOUS')
            tensor=step[0];c=tensor.get('nonfinite',{})
            if set(c)!={'nan','posinf','neginf','elements'} or any(type(x) is not int or x<0 for x in c.values()):
                raise ValueError('NONFINITE_COUNTS_REQUIRED')
            n=c['nan']+c['posinf']+c['neginf']
            if c['elements']<=0 or n>c['elements'] or tensor.get('finite')!=(n==0):
                raise ValueError('NONFINITE_COUNTS_CONTRADICTION')
            total+=n
        if require_nonfinite and not row.get('first_nonfinite_boundary'):
            raise ValueError('NONFINITE_BOUNDARY_REQUIRED')
    if require_nonfinite and not total:raise ValueError('NONFINITE_EFFECT_NOT_OBSERVED')
    return total


class BoundaryObserver:
    """First observed module output per model forward; not claimed kernel origin."""
    def __init__(self,model):
        self.events=[];self.step=-1;self.seen=False;self.hooks=[]
        def enter(*args):self.step+=1;self.seen=False
        self.hooks.append(model.register_forward_pre_hook(enter))
        for name,module in model.named_modules():
            def observe(mod,args,value,_name=name):
                import torch
                if self.seen:return
                values=[value] if torch.is_tensor(value) else list(value) if isinstance(value,(tuple,list)) else []
                for index,tensor in enumerate(values):
                    if not torch.is_tensor(tensor) or not tensor.is_floating_point():continue
                    c=counts(tensor)
                    if c['nan']+c['posinf']+c['neginf']:
                        self.events.append(dict(step=self.step,module=_name,output_index=index,
                            nonfinite=c,meaning='FIRST_OBSERVED_MODULE_OUTPUT_NOT_KERNEL_ORIGIN'))
                        self.seen=True;break
            self.hooks.append(module.register_forward_hook(observe))
    def close(self):
        for hook in self.hooks:hook.remove()
        self.hooks.clear()


def join_scalar_rows(workers,boundary,*,steps):
    """Cross-check independent module trace against full-vocabulary scalar rows."""
    validate(boundary['ranks'],ranks=2,steps=steps)
    if sorted(w.get('rank') for w in workers)!=[0,1]:raise ValueError('NONFINITE_SCALAR_RANKS_REQUIRED')
    joined=[]
    for worker in workers:
        phase=next(p for p in worker['phases'] if p['phase']=='fault')
        trace=next(r for r in boundary['ranks'] if r['rank']==worker['rank'])
        if len(phase['logits'])!=steps:raise ValueError('NONFINITE_SCALAR_STEPS_REQUIRED')
        for row,step in zip(phase['logits'],trace['logits']):
            s=row['statistics'];nonfinite=s['fault_nonfinite']
            if nonfinite!=step[0]['nonfinite']:raise ValueError('NONFINITE_SCALAR_TRACE_DISAGREEMENT')
            if nonfinite['nan']+nonfinite['posinf']+nonfinite['neginf']:
                if (s.get('statistics_status')!='UNAVAILABLE_NONFINITE'
                        or any(s.get(k) is not None for k in ('fault_nll','base_nll','kl_base_fault','js'))
                        or type(s.get('fault_first_nonfinite_index')) is not int):
                    raise ValueError('NONFINITE_PROBABILITY_OR_POSITION_INVALID')
                joined.append(dict(rank=worker['rank'],logical_request=row['logical_request'],
                    generation_position=row['position'],first_vocab_index=s['fault_first_nonfinite_index'],counts=nonfinite))
    return joined
