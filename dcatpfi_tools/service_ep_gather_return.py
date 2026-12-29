"""Bounded per-call checks on the two *different* reductions in non-SP MoE.

These are measurements for dedicated instances. They never call a collective,
read a model parameter, make an authorization decision or drive the scheduler.
"""
from hashlib import sha256
import torch

from fault_injection.b3.quant import same
from fault_injection.b3.service_expert_ownership import natural, require
from fault_injection.b3.service_expert_exchange import _digest


# The physical row budget and hidden width are checked at the DP call site.
# This independent bound applies to a single return, not to the sampling
# envelope of the TP communication probe or to the length of the session.
RETURN_ELEMENTS = 32 << 20
BLOCK_BYTES = 16 << 20


def _blocks(value):
    """Read rows in logical order. Never materialize the full expanded view."""
    src=value.detach()
    if src.numel()==0:
        return
    if src.ndim==0:
        src=src.reshape(1)
    row_bytes=(src.numel()//src.shape[0])*src.element_size()
    require(0<row_bytes<=BLOCK_BYTES,'EP_READ_ROW_BYTES')
    stride=BLOCK_BYTES//row_bytes
    for first in range(0,src.shape[0],stride):
        block=src.narrow(0,first,min(stride,src.shape[0]-first))
        yield block.contiguous().cpu()


def operand_digest(value,*,words=None):
    """One digest and one set of global coordinates, independent of chunking."""
    digest=sha256()
    size=value.numel()
    count=min(64,size) if words is not None else 0
    offset=0
    for block in _blocks(value):
        digest.update(memoryview(block.view(torch.uint8).numpy()).cast('B'))
        if count:
            data=block.view(torch.int16).view(-1)
            while len(words)<count:
                index=len(words)*(size-1)//max(count-1,1)-offset
                if index>=block.numel():
                    break
                words.append(int(data[index]))
            del data
        offset+=block.numel()
        del block
    require(offset==size and (words is None or len(words)==count),'EP_READ_EXTENT')
    return digest.hexdigest()


def capture(value):
    """Called before communication and on completion, including in-place returns."""
    require(value.dtype==torch.bfloat16 and value.ndim==2,'EP_RETURN_TYPE')
    require(0<value.numel()<=RETURN_ELEMENTS,'EP_RETURN_EXTENT')
    words=[]
    digest=operand_digest(value,words=words)
    return dict(shape=list(value.shape),words=words,sha256=digest)


def check_sum(a,b,c,source):
    """Check bounded BF16 pairs. No inference about wider reductions or HCCL."""
    rows,width=c['shape']
    require(natural(rows) and natural(width) and rows>0 and width>0 and len(source)<=rows
            and rows*width<=RETURN_ELEMENTS,'EP_SUM_EXTENT')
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
        require(value.shape==(2*self.record['extent'],self.site.hidden),'EP_DP_SEND_LAYOUT')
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

    def before_shared_gather(self,runner,group,value,metadata,dim):
        """Observe replicated shared weights with a TP split of the token axis."""
        self._check()
        t=self.call
        rank=self.record['rank']
        shared=runner.ascend_shared_experts
        require('shared_dp' not in t and 'tp' not in t and len(self.tp)==2
                and runner.routed_experts is self.site.module and group is not self.dp
                and shared.moe_config.tp_group is group and tuple(group.ranks)==self.tp
                and group.rank_in_group==self.tp.index(rank) and group.world_size==2
                and shared.parallel_mode().name=='SHARED_EXPERT_DATA_PARALLEL_ONLY'
                and shared.weights_replicated is True and runner._should_reduce_routed_before_combine()
                and not runner._fused_output_is_reduced and not runner._shared_gate_add_enabled
                and not runner._megamoe_shared_expert_fused and runner.routed_output_transform is None
                and runner.routed_scaling_factor==1,'EP_SHARED_DP_BRANCH')
        n=len(self.frame)
        require(type(dim) is int and dim==0 and type(metadata) is tuple and len(metadata)==2
                and all(map(natural,metadata)) and metadata==(n,(-n)%group.world_size)
                and value.shape==((n+metadata[1])//group.world_size,self.site.hidden),
                'EP_SHARED_DP_SPLIT')
        t.update(shared_dp=group,shared_runner=runner)
        self.record['shared_dp']=dict(metadata=list(metadata),send=capture(value))

    def after_shared_gather(self,group,output,crop):
        self._check()
        t=self.call
        n=len(self.frame)
        require(group is t['shared_dp'] and 'shared_crop' not in t
                and output.shape==(n+(-n)%len(self.tp),self.site.hidden)
                and same(crop,output[:n]),'EP_SHARED_DP_CROP')
        pieces=[capture(x) for x in output.chunk(len(self.tp),dim=0)]
        link=self.record['shared_dp']
        require(link['send']==pieces[group.rank_in_group],'EP_SHARED_DP_LOCAL')
        link['parts']=pieces
        link['crop']=capture(crop)
        t['shared_crop']=crop

    def before_routed_sum(self,group,value):
        """Read the DP crop before TP can overwrite its storage in place."""
        self._check()
        t=self.call
        require('tp' not in t and 'receive' in t and 'shared_crop' in t
                and group is t['shared_dp'] and tuple(group.ranks)==self.tp
                and group.rank_in_group==self.tp.index(self.record['rank'])
                and same(value,t['receive'][:len(self.frame)]),'EP_ROUTED_SOURCE')
        original=capture(value)
        self.record.update(routed_pre_sum=original, bad_before_sum=(~torch.isfinite(value)).any(-1).nonzero().flatten().tolist())
        require(original==self.record['dp_crop'],'EP_ROUTED_DRIFT')
        self.record['tp_tail']=dict(members=list(self.tp),routed=original,send=original)
        t.update(tp=group,routed=value)

    def after_routed_sum(self,group,result):
        self._check()
        t=self.call
        require(group is t['tp'] and tuple(group.ranks)==self.tp and 'reduced' not in t
                and 'shared_crop' in t and result.shape==t['routed'].shape,'EP_ROUTED_GROUP')
        self.record['tp_tail']['receive']=capture(result)
        t['reduced']=result

    def shared_join(self,runner,*,add_args,add_result,reader,foreach):
        """Match actual add inputs and the first reader after the join."""
        self._check()
        t=self.call
        require('reduced' in t and 'next_reader' not in t and runner is t['shared_runner']
                and len(add_args)==2 and type(foreach) is bool
                and runner._plain_tail_add is (not foreach),'EP_ROUTED_JOIN')
        x,y=add_args
        out=add_result
        if foreach:
            require(len(x)==len(y)==len(out)==1,'EP_SHARED_ARITY')
            x,y,out=x[0],y[0],out[0]
        require(same(x,t['shared_crop']) and same(y,t['reduced']) and same(out,reader)
                and x.shape==y.shape==out.shape and x.device==y.device==out.device
                and len({v.untyped_storage().data_ptr() for v in (x,y,out)})==3,
                'EP_ROUTED_ADD')
        tail=self.record['tp_tail']
        shared=capture(x)
        consumed=capture(y)
        require(shared==self.record['shared_dp']['crop'] and consumed==tail['receive'],
                'EP_ROUTED_ADD_CHANGED')
        tail.update(consumer=consumed,shared=shared,joined=capture(out),next_read=capture(reader),
                    mode='routed_first_foreach' if foreach else 'routed_first_add')
        t['next_reader']=True

    def before_tp_sum(self,group,*,shared,add_args,add_result,value,foreach):
        """Observe at GroupCoordinator.all_reduce before delegating to the real call."""
        self._check()
        t=self.call
        rank=self.record['rank']
        require('receive' in t and 'tp' not in t and 'shared_dp' not in t and len(self.tp)==2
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
        require('tp' in t and 'shared_dp' not in t and group is t['tp'] and tuple(group.ranks)==self.tp
                and group.rank_in_group==self.tp.index(self.record['rank'])
                and 'next_reader' not in t and same(result,reader)
                and result.shape==t['routed'].shape,'EP_TP_READER')
        self.record['tp_tail'].update(receive=capture(result),consumer=capture(reader))
        t['next_reader']=True


def check_shared_gather(by_rank,team):
    """Verify physical parts in real group order. Exclude all tail padding."""
    from fault_injection.b3.service_gate_call import expected_rows
    from fault_injection.b3.quant_squeeze import Span
    parts=[by_rank[r]['shared_dp']['send'] for r in team]
    source=by_rank[team[0]]['source']
    n=len(source)
    # Split and crop the physical runner tensor. The runner can already have
    # added a tail before the shared expert applies its own split padding.
    valid=sum(token is not None for token in source)
    require(n>0 and all(token is None for token in source[valid:]),'EP_SHARED_DP_PREFIX')
    pad=(-n)%len(team)
    local=(n+pad)//len(team)
    spans=[Span('valid',0,valid)] if valid else []
    counts=expected_rows(spans,local,len(team),'SHARED_EXPERT_DATA_PARALLEL_ONLY')
    first=by_rank[team[0]]['shared_dp']
    for rank,part in zip(team,parts,strict=True):
        record=by_rank[rank]
        data=record['shared_dp']
        tail=record['tp_tail']
        size=tail['shared']['shape'][1]
        require(all(map(natural,data['metadata'])) and data['metadata']==[n,pad]
                and data['parts']==parts and part['shape']==[local,size]
                and _digest(part['sha256']) and len(part['words'])==min(64,local*size)
                and all(type(w) is int and -32768<=w<32768 for w in part['words'])
                and data['crop']==first['crop']==tail['shared']
                and record['routed_pre_sum']==tail['routed']==tail['send']
                and record['local_reader']==record['final']==tail['routed']['sha256']
                and tail['joined']==tail['next_read']
                and len(record['source'])==n
                and [x is not None for x in record['source']]==[x is not None for x in source],
                'EP_SHARED_DP_RETURN')
    return counts


def check_returns(tp,records):
    by_rank={r['rank']:r for r in records}
    full=['tp_tail' in r for r in records]
    require(not any(full) or all(full) and all(len(t)==2 for t in tp),'EP_TP_INCOMPLETE')
    early=['shared_dp' in r for r in records]
    require(not any(early) or all(early) and all(full),'EP_SHARED_DP_INCOMPLETE')
    require(all(('routed_pre_sum' in r)==e for r,e in zip(records,early,strict=True)), 'EP_SHARED_DP_INCOMPLETE')
    shared_rows=[]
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
        modes=('routed_first_add','routed_first_foreach') if all(early) else ('add','foreach')
        require(tails[0]['mode']==tails[1]['mode'] in modes,'EP_TP_MODE')
        if all(early):
            shared_rows.append(check_shared_gather(by_rank,team))
        for rank,t in zip(team,tails,strict=True):
            source=by_rank[rank]['source']
            require(all(map(natural,t['members'])) and tuple(t['members'])==team
                    and t['receive']==t['consumer']==tails[0]['receive']
                    and t['routed']['shape'][0]==len(source) and t['routed']==by_rank[rank]['dp_crop'],'EP_TP_RETURN')
            if all(early):
                add_words+=check_sum(t['shared'],t['receive'],t['joined'],source)
            else:
                add_words+=check_sum(t['shared'],t['routed'],t['send'],source)
        tp_words+=check_sum(tails[0]['send'],tails[1]['send'],tails[0]['receive'],
                            by_rank[team[0]]['source'])
    if all(early):
        return dict(dp_sum_words=dp_words,shared_add_words=add_words,tp_sum_words=tp_words,
                    tp_reduction_observed=True,shared_join_observed=True,
                    shared_rows_by_tp=shared_rows,endpoint='reader_after_routed_sum_and_shared_add')
    return dict(dp_sum_words=dp_words,shared_add_words=add_words,tp_sum_words=tp_words,
                tp_reduction_observed=all(full),shared_join_observed=all(full),
                endpoint='reader_after_tp_sum' if all(full) else 'first_reader_after_dp_scatter_crop')
