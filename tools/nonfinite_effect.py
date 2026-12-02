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
