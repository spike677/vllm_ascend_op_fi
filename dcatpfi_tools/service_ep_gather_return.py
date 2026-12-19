"""Bounded per-call checks on the two *different* reductions in non-SP MoE.

These are measurements for dedicated instances. They never call a collective,
read a model parameter, make an authorization decision or drive the scheduler.
"""
import torch

from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_ownership import natural, require
from fault_injection.b3.service_tp_trace import sample
from fault_injection.b3.service_expert_exchange import _digest


def capture(value):
    """Called before communication and on completion, including in-place returns."""
    require(value.dtype==torch.bfloat16 and value.ndim==2,'EP_RETURN_TYPE')
    s=sample(value)
    return dict(shape=s['shape'],words=s['words'],sha256=s['sha256'])


def check_sum(a,b,c,source):
    """Check bounded BF16 pairs. No inference about wider reductions or HCCL."""
    rows,width=c['shape']
    require(natural(rows) and natural(width) and rows>0 and width>0 and len(source)<=rows
            and rows*width<=8*1024*1024,'EP_SUM_EXTENT')
    n=min(rows*width,64)
    take=[i for i in range(n) if (j:=i*(rows*width-1)//max(n-1,1)//width)<len(source)
          and source[j] is not None]
    vectors=[]
    for x in (a,b,c):
        require(x['shape']==[rows,width] and all(map(natural,x['shape'])) and _digest(x['sha256'])
                and len(x['words'])==n and all(type(w) is int and -32768<=w<32768
                    for w in x['words']),'EP_SUM_SAMPLE')
        v=torch.tensor([x['words'][i] for i in take],dtype=torch.int16).view(torch.bfloat16)
        require(torch.isfinite(v).all().item(),'EP_SUM_NONFINITE')
        vectors.append(v)
    x,y,z=vectors
    require(torch.equal((x.float()+y.float()).bfloat16(),z),'EP_SUM_VALUE')
    return len(take)


class GatherReturn:
    """Observe the actual DP column followed, when visible, by a TP row.

    The TP tail here is specifically the plain/foreach shared addition followed
    by an unreduced routed partial's all-reduce. Early and fused shared gate
    reductions must not be attributed to this path.
    """
    def before_scatter(self,column,value,dim):
        self._check()
        t=self.call
        require(column is self.dp and type(dim) is int and dim==0 and 'send' not in t
                and 'combined' in t and same(t['combined'],value),'EP_DP_SEND')
        self.record['dp_send']=[capture(part) for part in value.chunk(2)]
        t['send']=value

    def after_scatter(self,column,result):
        self._check()
        t=self.call
        require(column is self.dp and 'send' in t and 'receive' not in t
                and result.shape==(self.record['extent'],self.site.hidden),'EP_DP_RECV')
        self.record['dp_receive']=capture(result)
        self.record['dp_crop']=capture(result[:len(self.frame)])
        t['receive']=result

    def before_tp_sum(self,group,*,shared,add_args,add_result,value,foreach):
        """Observe at GroupCoordinator.all_reduce before delegating to the real call."""
        self._check()
        t=self.call
        rank=self.record['rank']
        require('receive' in t and 'tp' not in t and len(self.tp)==2
                and tuple(group.ranks)==self.tp and group.rank_in_group==self.tp.index(rank)
                and group is not self.dp and type(foreach) is bool
                and len(add_args)==2,'EP_TP_GROUP')
        if foreach:
            left,right=add_args
            require(len(left)==len(right)==len(add_result)==1,'EP_SHARED_ARITY')
            x,y,out=left[0],right[0],add_result[0]
        else:
            x,y=add_args
            out=add_result
        require(same(shared,x) and same(t['receive'][:len(self.frame)],y)
                and x.untyped_storage().data_ptr()!=y.untyped_storage().data_ptr() and same(out,value)
                and x.shape==y.shape==value.shape and x.dtype==y.dtype==value.dtype==torch.bfloat16
                and x.device==y.device==value.device,'EP_SHARED_SOURCE')
        self.record['tp_tail']=dict(members=list(self.tp),mode='foreach' if foreach else 'add',
                                    shared=capture(x),routed=capture(y),send=capture(value))
        t.update(tp=group,routed=y)

    def after_tp_sum(self,group,result,reader):
        self._check()
        t=self.call
        require('tp' in t and group is t['tp'] and tuple(group.ranks)==self.tp
                and group.rank_in_group==self.tp.index(self.record['rank'])
                and 'next_reader' not in t and same(result,reader)
                and result.shape==t['routed'].shape,'EP_TP_READER')
        self.record['tp_tail'].update(receive=capture(result),consumer=capture(reader))
        t['next_reader']=True


def check_returns(tp,records):
    by_rank={r['rank']:r for r in records}
    full=['tp_tail' in r for r in records]
    require(not any(full) or all(full) and all(len(t)==2 for t in tp),'EP_TP_INCOMPLETE')
    dp_words=tp_words=add_words=0
    for engine,team in enumerate(tp):
        for rank in team:
            r=by_rank[rank]
            pair=[by_rank[i] for i in r['column']]
            require(all(len(item['dp_send'])==2 for item in pair)
                    and r['dp_receive']['shape'][0]==r['extent']
                    and r['dp_crop']['shape']==[len(r['source']),r['dp_receive']['shape'][1]]
                    and r['dp_crop']==r['local_crop_read'],'EP_DP_BOUNDS')
            dp_words+=check_sum(*(item['dp_send'][engine] for item in pair),r['dp_receive'],r['source'])
        if not any(full):
            continue
        tails=[by_rank[i]['tp_tail'] for i in team]
        require(tails[0]['mode']==tails[1]['mode'] in ('add','foreach'),'EP_TP_MODE')
        for rank,t in zip(team,tails,strict=True):
            source=by_rank[rank]['source']
            require(all(map(natural,t['members'])) and tuple(t['members'])==team
                    and t['receive']==t['consumer']==tails[0]['receive']
                    and t['routed']['shape'][0]==len(source) and t['routed']==by_rank[rank]['dp_crop'],'EP_TP_RETURN')
            add_words+=check_sum(t['shared'],t['routed'],t['send'],source)
        tp_words+=check_sum(tails[0]['send'],tails[1]['send'],tails[0]['receive'],
                            by_rank[team[0]]['source'])
    return dict(dp_sum_words=dp_words,shared_add_words=add_words,tp_sum_words=tp_words,
                tp_reduction_observed=all(full),shared_join_observed=all(full),
                endpoint='reader_after_tp_sum' if all(full) else 'first_reader_after_dp_scatter_crop')
