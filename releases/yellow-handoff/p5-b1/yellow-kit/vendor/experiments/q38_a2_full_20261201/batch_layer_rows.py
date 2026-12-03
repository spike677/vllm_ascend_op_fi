"""Read-only decoder boundary hashes for a never-attached B8 contrast."""
import re
from recovery_request_rows import RequestRows


class LayerRows:
    def __init__(self,runner):
        self.runner=runner;self.hooks=[];self.events=[];self.calls={};self.sites=[]
        selected=[]
        for name,module in runner.model.named_modules():
            match=re.search(r'(?:^|\.)layers\.(\d+)$',name)
            if match:selected.append((int(match.group(1)),name,module))
        if not selected or len({i for i,n,m in selected})!=len(selected):
            raise ValueError('B8_DECODER_LAYER_CHAIN_AMBIGUOUS')
        selected.sort()
        if [i for i,n,m in selected]!=list(range(len(selected))):raise ValueError('B8_DECODER_LAYER_CHAIN_INCOMPLETE')
        try:
            for index,name,module in selected:
                self.sites.append(dict(index=index,name=name,type=type(module).__module__+'.'+type(module).__qualname__))
                def pre(mod,args,kwargs,name=name,index=index):self.observe(index,name,'input',list(args)+list(kwargs.values()))
                def post(mod,args,kwargs,output,name=name,index=index):
                    self.observe(index,name,'output',list(output) if isinstance(output,(tuple,list)) else [output])
                self.hooks.append(module.register_forward_pre_hook(pre,with_kwargs=True))
                self.hooks.append(module.register_forward_hook(post,with_kwargs=True))
        except BaseException:self.close();raise

    def observe(self,index,name,stage,values):
        import torch
        tensors=[v for v in values if torch.is_tensor(v) and v.is_floating_point() and v.ndim==2]
        observer=RequestRows(self.runner);observer.observe('hidden',tensors)
        key=(name,stage);self.calls[key]=self.calls.get(key,0)+1
        self.events.append(dict(index=index,site=name,stage=stage,call=self.calls[key],rows=observer.pending))

    def close(self):
        for hook in self.hooks:hook.remove()
        self.hooks=[]
        return dict(sites=self.sites,events=self.events,scope='DECODER_LAYER_INPUT_OUTPUT_FULL_REQUEST_HIDDEN_SLICES')


def first_difference(before,after):
    def records(trace):
        out={};sites={}
        for rank in trace:
            data=rank.get('layer_rows')
            if not data or not data.get('sites'):raise ValueError('B8_LAYER_BOUNDARIES_NOT_CAPTURED')
            sites[rank['rank']]=data['sites']
            for event in data['events']:
                for row in event['rows']:
                    key=(rank['rank'],event['index'],event['stage'],row['logical_request'],row['position'])
                    if key in out:raise ValueError('B8_LAYER_REQUEST_DUPLICATED')
                    out[key]=dict(site=event['site'],hidden=row['hidden'],batch_size=len(event['rows']),request_id=row['request_id'])
            expected=len(data['sites'])*2*32
            if sum(k[0]==rank['rank'] for k in out)!=expected:raise ValueError('B8_LAYER_POSITION_COVERAGE_INCOMPLETE')
        return out,sites
    a,sa=records(before);b,sb=records(after)
    if sa!=sb or a.keys()!=b.keys():raise ValueError('B8_LAYER_CHAIN_OR_REQUEST_JOIN_CHANGED')
    # Earliest decoder boundary, separately for each logical request/position.
    changed=[];seen=set()
    for k in sorted(a,key=lambda k:(k[4],k[1],0 if k[2]=='input' else 1,k[0],k[3])):
        request=(k[0],k[3],k[4])
        if request not in seen and a[k]['hidden']!=b[k]['hidden']:
            seen.add(request);changed.append(dict(rank=k[0],layer_index=k[1],stage=k[2],logical_request=k[3],position=k[4],before=a[k],after=b[k]))
    return dict(first=changed[0] if changed else None,per_request_position=changed,
        limitation='First observed decoder boundary; input differences can originate before the decoder. This does not claim a kernel root cause.')
