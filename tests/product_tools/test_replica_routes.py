"""Independent negative controls for EP domain and TP provenance, not device qualification."""
from copy import deepcopy
from dataclasses import replace
import unittest

import torch

from replica_routes import (Domain, Origin, routed, overflow_reference, selector_reference,
                            tp_routes)


Q=((7,1),(12,3))
V=(tuple(range(0,16,2)), tuple(range(1,16,2)))


def domain(tp, counts, dispatch='AllToAllV'):
    origins=tuple(Origin(i,'shared-label',1,0,pos) for i,n in enumerate(counts) for pos in range(n))
    return Domain('service',8,tp,(tp[1]+tp[0])[::-1],origins,dispatch)


def reports(d, ids, mapping, shared=1, reverse=False):
    n=len(mapping)
    owners={i:d.ep[i%len(d.ep)] for i in range(n)}
    by_rank={r:dict(run=d.run, rank=r, step=d.step, dispatch=d.dispatch,ep=d.ep,
                    rows=[dict(kind='padding',origin=None)],ok=True) for r in d.ep}
    destinations=[]
    counts=[0]*n
    for i,o in enumerate(d.origins):
        for rank in d.tp[o.engine]:
            # Duplicate TP selector observations. Shared entries are not routed pairs.
            row=dict(kind='valid',origin=o,prepare_origin=o,source_rank=rank,logical=ids[i],
                     physical=tuple(mapping[e] for e in ids[i])+tuple(range(n,n+shared)))
            by_rank[rank]['rows'].append(row)
    for i in (reversed(range(len(ids))) if reverse else range(len(ids))):
        o=d.origins[i]
        for col,expert in enumerate(ids[i]):
            physical=mapping[expert]
            destinations.append(dict(origin=o,column=col,rank=owners[physical],expert=physical,
                                step=d.step,run=d.run,dispatch=d.dispatch,expert_slot=counts[physical]))
            counts[physical]+=1
    for r in by_rank.values():
        if len(r['rows'])==1:
            r['rows'].append(dict(kind='dummy',origin=None))
    return list(by_rank.values()),owners,destinations[::-1]


def capacity_case(dispatch, reverse):
    d=domain(Q,[5,5],dispatch)
    ids=[(0,)]*3+[(2,)]*2+[(1,)]*3+[(2,)]*2
    mapping=(1,3,0,2)
    rows,owners,order=reports(d,ids,mapping,reverse=reverse)
    selection=routed(d,rows,mapping,topk=1,shared=1)
    weights=torch.full((10,2),.75)
    weights[:,1]=1
    result,m=overflow_reference(d,selection,owners,order,weights)
    return m,weights,result


def reduction(group, seq, dummy, alternate=False):
    shape=[4,8]
    def event(op,dtype,sz,original):
        return dict(op=op,dtype='torch.'+dtype,shape=sz,original=original,group=list(group))
    events=([event('MAX','float32',[8],False),event('SUM','int8',shape,False)] if alternate else
            [event('SUM','bfloat16',shape,True)])
    return dict(events=events,input_shape=shape,alias=not alternate,site='projection',
                sequence=seq,dummy=dummy)


def reductions(tp):
    return [dict(rank=rank,engine=e,ok=True,run='service',
            calls=[reduction(g,5,True)] if e else [reduction(g,10,False),reduction(g,11,False,True)])
            for e,g in enumerate(tp) for rank in g]


def _fused_return(path, d, hidden, ids, borrowed, mask):
    """Stop at the opaque op. An input weight is not proof of its use by the kernel."""
    import __future__
    import ast
    from hashlib import sha256
    from types import SimpleNamespace as NS
    from typing import cast

    raw=path.with_name('moe_comm_method.py').read_bytes()
    digest=sha256(raw).hexdigest()
    if not __debug__ or digest not in {
        '5c10acb1b3a8907e55e5140c3475ca0e6af6de29dd857caaf3143ec0556f7ad0',
        '5be213bfe265f8c6240fb111bbb2a0b1edfdf7920e3d5966a159651e13b3b494',
        'bbf6003546dd6e3b078a7ae656b44133697454ef9e637181bab5422a9e7add8e',
    }:
        raise ValueError('FUSED_FIXTURE')
    cls,=[c for c in ast.parse(raw).body if isinstance(c,ast.ClassDef) and c.name=='FusedMC2CommImpl']
    methods=[f for f in cls.body if getattr(f,'name',None) in ('fused_experts','_apply_cann_mega_moe')]
    assert len(methods)==2 and not any(m.decorator_list for m in methods)
    weights=NS(w1=[object()],w2=[object()],w1_scale=[object()],w2_scale=[object()],
               w1_scale_bias=[object()],w2_scale_bias=[object()],shared_w1=None)
    class Dispatcher:
        ep_world_size=len(d.ep)
        moe_all_to_all_group_name=d.ep
        global_bs=0
        max_num_tokens_per_rank=len(borrowed)
    def plain(**kw):
        assert kw['group']==d.ep and kw['world_size']==len(d.ep)
        calls.append(('dispatch_ffn_combine',kw['x'],kw['expert_idx'],kw['probs'],kw['x_active_mask'],
                      kw['weight1'],kw['weight2'],kw['scale1'],kw['scale2'],kw['out'],kw['expert_token_nums']))
    def mega(x,e,p,w1,w2,buf,**kw):
        calls.append(('mega_moe',x,e,p,kw['x_active_mask'],w1,w2,
                      kw['l1_weights_sf'],kw['l2_weights_sf'],x,buf))
        return x,buf
    mode=NS(is_decode_only_node=False)
    api=dict(torch=NS(ops=NS(_C_ascend=NS(dispatch_ffn_combine=plain)),nn=torch.nn,
                      empty_like=torch.empty_like,int8=torch.int8,int32=torch.int32,float32=torch.float32),
             _EXTRA_CTX=mode,cast=cast,FusedExpertsResult=NS,TokenDispatcherWithMC2=Dispatcher,
             get_ascend_config=lambda:NS(mega_moe_max_tokens=32),
             moe_utils=NS(_get_cann_mega_moe_quant_settings=lambda _:(1,2,3)),
             get_current_hardware_profile=lambda:NS(supports=lambda cap:False),
             HardwareCapability=NS(CANN_MEGAMOE_MXFP=object()))
    exec(compile(ast.Module(methods,type_ignores=[]),str(path.with_name('moe_comm_method.py')),
                 'exec',flags=__future__.annotations.compiler_flag),api)
    group=type('FusedCalls',(),{f.name:api[f.name] for f in methods})()
    group.token_dispatcher=Dispatcher()
    group.enable_fused_mc2=1
    group.mega_moe_symm_buffer=NS()
    group.expert_token_nums=object()
    group.swiglu_limit=1.
    group.mega_moe=mega
    packet=NS(layer=NS(),hidden_states=hidden,topk_ids=ids,topk_weights=borrowed,
              weights=weights,routing=NS(mc2_mask=mask),quant=NS(quant_type='fixture'))
    providers=[]
    for enabled in (False,True):
        calls=[]
        mode.use_mega_moe=enabled
        out=group.fused_experts(packet)
        (provider,x,e,p,active,w1,w2,s1,s2,y,tokens),=calls
        assert provider==('mega_moe' if enabled else 'dispatch_ffn_combine')
        assert x is hidden and torch.equal(e,ids) and torch.equal(active.bool(),mask)
        assert p.dtype==torch.float32 and torch.equal(p,borrowed.float())
        assert w1 is weights.w1 and w2 is weights.w2
        assert s1 is weights.w1_scale and s2 is weights.w2_scale
        assert out.routed_out is y and out.expert_tokens is tokens
        providers.append(provider)
    return dict(events=providers,source=digest,kernel_contribution_proven=False)


def dispatch_order(keys,reverse=False):
    slots=torch.arange(len(keys)-1,-1,-1) if reverse else torch.arange(len(keys))
    order=slots[keys[slots].argsort(stable=True)]
    mapping=order.argsort().int()
    assert not torch.equal(mapping.long(),order)
    assert not torch.equal(keys[mapping.long()],keys[order])
    return order,mapping


def replay_weighted_return(path, tp, counts, *, reverse=False):
    """Exercise archive methods, with CPU substitutes only below the Python call boundary."""
    import __future__
    import ast
    from hashlib import sha256
    from types import SimpleNamespace as NS

    raw=path.read_bytes()
    digest=sha256(raw).hexdigest()
    # Immutable offline fixtures only. Never select a running dispatcher by digest.
    if not __debug__ or digest not in {
        '56fbb77ac5994cfe92cef6fc843a806dde53f85fccdb4e7525f3242c47f84ff7',
        '1638f673bd4ed58af2e996c20a0197a076e5f6ba7420eba447f0ee75430d96a5',
        '73e5be7f7260a4458408a5fd21f4c1ab664ac4d0455bb6c81cb8cd6d57c29b0a',
    }:
        raise ValueError('DISPATCHER_FIXTURE')
    tree=ast.parse(raw)
    events=[]
    def unpermute(permuted_tokens, sorted_indices, probs=None, restore_shape=None):
        if probs is None:
            assert sorted_indices is meta.reversed_global_input_permutation_mapping
            events.append('global_inverse')
            return permuted_tokens[sorted_indices.long()]
        assert probs.dtype==permuted_tokens.dtype and torch.equal(probs,borrowed.to(probs.dtype))
        assert torch.equal(sorted_indices,local) and sorted_indices.dtype==torch.int32
        if restore_shape is not None:
            assert restore_shape==meta.hidden_shape_before_permute and events[-1]=='wait'
        events.append('weighted_return')
        x=permuted_tokens[sorted_indices.long()].view(len(probs),k,-1)
        return (x*probs.unsqueeze(-1)).sum(1)

    def exchange(x,send,receive,group):
        assert group==d.ep and send is meta.input_splits and receive is meta.output_splits
        assert torch.equal(x,permuted)
        events.append('exchange')
        return None,x.clone(),NS(wait=lambda:events.append('wait'))

    def mc2(**kw):
        assert kw['expand_x'] is hidden and kw['expert_ids'] is meta.topk_ids
        assert kw['ep_send_counts'] is meta.ep_recv_counts and kw['group_ep']==d.ep
        assert kw['assist_info_for_combine'] is meta.assist_info_for_combine
        assert kw['expert_scales'].dtype==torch.float32 and torch.equal(kw['expert_scales'],borrowed.float())
        if kw['global_bs']==0:
            assert kw['x_active_mask'] is meta.mc2_mask
        else:
            assert 'x_active_mask' not in kw
        events.append('mc2_operands')
        return sentinel

    def dispatcher(suffix,methods):
        c,=[cls for cls in tree.body if isinstance(cls,ast.ClassDef) and cls.name=='TokenDispatcherWith'+suffix]
        body=[x for x in c.body if isinstance(x,ast.FunctionDef) and x.name in methods]
        assert len(body)==len(methods) and not any(x.decorator_list for x in body)
        ops=NS(npu_moe_token_unpermute=unpermute,npu_moe_distribute_combine_v2=mc2)
        api=dict(torch=torch,torch_npu=ops,DeviceOperator=ops,async_all_to_all=exchange,
                 get_ascend_config=lambda:NS(combine_quant_mode=0),QuantType=NS(W8A8MXFP=object()))
        exec(compile(ast.Module(body,type_ignores=[]),str(path),'exec',
                     flags=__future__.annotations.compiler_flag),api)
        return type(suffix,(),{key:api[key] for key in methods})()

    k,total=(8,256) if tp==Q else (6,384)
    mapping=tuple(reversed(range(total)))
    logical=[(0,*range(1+n*(k-1),1+(n+1)*(k-1))) for n in range(sum(counts))]
    source=torch.full((sum(counts),k),.125,dtype=torch.bfloat16)
    summary={}
    for branch,cls,extra in [('AllGather','AllGather',[]),
                             ('AllToAllV','All2AllV',['_combine_preprocess','_combine_postprocess']),
                             ('MC2','MC2',['get_combine_mc_kwargs'])]:
        obj=dispatcher(cls,['token_combine',*extra])
        d=domain(tp,counts,branch)
        rows,owners,order=reports(d,logical,mapping,shared=0,reverse=reverse)
        selected=routed(d,rows,mapping,topk=k,shared=0)
        borrowed,metrics=overflow_reference(d,selected,owners,order,source)
        assert torch.all(source==.125) and torch.equal(source[:,1:],borrowed[:,1:])
        assert metrics['changed']==len(logical)-1 and borrowed[:,0].nonzero().tolist()==[
            [len(logical)-1 if reverse else 0]]
        # Sort the source and received peer segments by expert. The inverse
        # reader needs the destination of each original slot at both stages.
        n=source.numel()
        output=torch.arange(1,n+1,dtype=source.dtype).view(n,1)
        keys=torch.tensor([[mapping[j] for j in row] for row in logical]).flatten()
        order,local=dispatch_order(keys,reverse)
        permuted=output[order]
        # Simulate independent per-peer expert namespaces in the received rows.
        per_peer=max(3,n//3)
        remote_keys=keys[order].remainder(per_peer)
        received,remote=dispatch_order(remote_keys)
        hidden=permuted[received] if branch=='AllToAllV' else permuted
        shape=(len(logical),1)
        meta=NS(expanded_row_idx=local,topk_weights=borrowed,restore_shape=shape,
                reversed_local_input_permutation_mapping=local,reversed_global_input_permutation_mapping=remote,
                hidden_shape_before_permute=shape,hidden_shape=shape,input_splits=object(),output_splits=object(),
                expert_map=torch.tensor(mapping),topk_ids=torch.tensor([[mapping[j] for j in row] for row in logical]),
                ep_recv_counts=object(),tp_recv_counts=object(),assist_info_for_combine=object(),expand_scales=None,
                quant=NS(quant_type='local',comm_quant_mode=None,dispatch_with_quant=False),
                mc2_mask=torch.ones(len(logical),dtype=torch.bool))
        events.clear()
        obj.num_local_experts=total//len(d.ep)
        obj.ep_group=d.ep
        if branch=='MC2':
            sentinel=object()
            obj.moe_expert_num=total
            obj.mc2_comm_alg=None
            obj.fault_tolerance_enabled=obj.need_extra_args=False
            obj.moe_all_to_all_group_name=d.ep
            obj.ep_world_size,obj.ep_rank_id=len(d.ep),0
            for obj.global_bs in (0,len(logical)):
                assert obj.token_combine(hidden,meta) is sentinel
            assert events==['mc2_operands']*2
        else:
            result=obj.token_combine(hidden,meta)
            assert events==(['global_inverse','exchange','wait'] if branch=='AllToAllV' else [])+['weighted_return']
            assert torch.equal(result,(output.view(shape[0],k)*borrowed).sum(1,keepdim=True))
            assert not torch.equal(result,(output.view(shape[0],k)*source).sum(1,keepdim=True))
        summary[branch]=dict(events=events.copy(),metrics=metrics,non_self_inverse=True)
    d=domain(tp,counts,'FusedMC2')
    rows,owners,order=reports(d,logical,mapping,shared=0,reverse=reverse)
    selected=routed(d,rows,mapping,topk=k,shared=0)
    fused,stats=overflow_reference(d,selected,owners,order,source)
    assert torch.equal(fused,borrowed)
    summary['FusedMC2']=dict(_fused_return(path,d,output.view(len(logical),k),
                                         meta.topk_ids,fused,meta.mc2_mask),metrics=stats)
    return dict(source=digest,dp_counts=counts,reverse=reverse,branches=summary,device=False,
                collective_observed=False,actual_dispatch=False)


class Routes(unittest.TestCase):
    def test_non_self_inverse_peer_and_source_order(self):
        for experts,k in ((256,8),(384,6)):
            for reverse in (False,True):
                keys=experts-1-torch.tensor([[0,*range(1+r*(k-1),1+(r+1)*(k-1))]
                                             for r in range(11)]).flatten()
                order,local=dispatch_order(keys,reverse)
                received,remote=dispatch_order(keys[order].remainder(len(keys)//3))
                original=torch.arange(len(keys))
                exchanged=original[order][received]
                self.assertTrue(torch.equal(exchanged[remote.long()][local.long()],original))
                self.assertFalse(torch.equal(exchanged[remote.long()][order],original))

    def test_global_expert_and_order(self):
        for branch in ('AllGather','AllToAllV','MC2','FusedMC2'):
            for rev,target in [(False,9),(True,3)]:
                m,weights,out=capacity_case(branch,rev)
                self.assertEqual((m['expert'],m['physical'],m['capacity'],m['assigned']),(2,0,3,4))
                self.assertEqual((m['valid_pairs'],m['changed']),(10,1))
                self.assertEqual((out!=weights).nonzero().tolist(),[[target,0]])
                self.assertEqual(out[target,0],0)
                self.assertEqual(weights[target,0],.75)

    def test_zero_rank_and_holes(self):
        d=domain(V,[8,0],'MC2')
        ids=[(0,)+tuple(range(1+5*i,6+5*i)) for i in range(8)]
        mapping=tuple(range(384))
        rows,owners,order=reports(d,ids,mapping)
        for r in rows:
            r['rows'].insert(2,dict(kind='padding',origin=None))
        selection=routed(d,rows,mapping,topk=6,shared=1)
        out,m=overflow_reference(d,selection,owners,order,torch.ones((8,7)))
        self.assertEqual((m['valid_pairs'],m['capacity'],m['changed']),(48,1,7))
        self.assertEqual(out[:,0].tolist(),[1.0]+[0.0]*7)
        self.assertTrue((out[:,1:]==1).all().item())
        self.assertFalse(m['actual_consumption'])
        with self.assertRaisesRegex(ValueError,'MISSING_EP'):
            routed(d,rows[:-1],mapping,topk=6,shared=1)

    def test_first_missing_link(self):
        d=domain(Q,[1,1])
        mapping=(0,1,2,3)
        rows,owners,dest=reports(d,[(0,1),(2,3)],mapping)
        def select(items):
            return routed(d,items,mapping,topk=2,shared=1)
        valid=select(rows)
        for k,v in [('run','other'),('step',9),('dispatch','AllGather'),('ok',False),('ep',d.ep[::-1])]:
            bad=deepcopy(rows)
            bad[1][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):select(bad)
        for k,v in [('source_rank',99),('prepare_origin',None),('kind','dummy'),('logical',(1,1))]:
            bad=deepcopy(rows)
            bad[0]['rows'][1][k]=v
            with self.subTest(row=k),self.assertRaises(ValueError):select(bad)
        wrong=deepcopy(rows)
        wrong[0]['rows'][1].update(logical=(3,2),physical=(3,2,4))
        with self.assertRaisesRegex(ValueError,'REPLICA_CONFLICT'):select(wrong)
        for stale in (dest[:-1], dest+dest[:1], [dict(dest[0],rank=98)]+dest[1:],
                      [dict(dest[0],step=1)]+dest[1:]):
            with self.assertRaises(ValueError):
                overflow_reference(d,valid,owners,stale,torch.ones((2,3)))
        with self.assertRaises(ValueError):
            overflow_reference(replace(d,step=12),valid,owners,dest,torch.ones((2,3)))

    def test_selector_origin_and_mapping(self):
        d=domain(Q,[2,1])
        def select(ids, mapping):
            items,_,_=reports(d,ids,mapping)
            return routed(d,items,mapping,topk=2,shared=1)
        before=select([(0,1),(1,2),(2,3)],(0,1,2,3))
        after=select([(0,2),(2,1),(2,3)],(0,1,3,2))
        order=d.origins[::-1]
        scores=torch.tensor([[3.,.6,.5,.1],[.3,3.,2.6,.2],[.2,.1,3.,2.1]])
        prepared=scores.flip(0)
        args=[d,before,after,scores,prepared,prepared.round(),order]
        m=selector_reference(*args,hash_router=False)
        self.assertEqual([m[k] for k in ('changed_sets','order_only','mapping_only')],[1,1,1])
        self.assertFalse(m['consumer_proven'])
        with self.assertRaisesRegex(ValueError,'SELECTOR_ORIGIN'):selector_reference(*args,hash_router=True)
        for pos,bad in [(6,d.origins),(4,scores),(5,prepared),(3,torch.zeros((3,5120))),
                        (1,replace(before,domain=replace(d,step=9)))]:
            modified=list(args)
            modified[pos]=bad
            with self.subTest(pos=pos),self.assertRaises(ValueError):selector_reference(*modified,hash_router=False)

    def test_each_tp_group(self):
        for tp in (Q,V):
            rows=reductions(tp)
            result=tp_routes('service',tp,rows[::-1])
            a,b=result['groups']
            self.assertEqual([a['business_bf16_arguments'],b['business_bf16_arguments']],[1,0])
            self.assertEqual(a['calls'][1]['route'],'FRAMEWORK_CHANNEL_MAX_INT8_SUM')
            self.assertFalse(result['native_proven'])
            for row in rows:
                if row['engine']==1:
                    row['calls'][0]['events'][0]['op']='REDUCE_SCATTER'
            self.assertEqual(tp_routes('service',tp,rows)['groups'][1]['calls'][0]['route'],'REDUCE_SCATTER')
            rows[-1]['calls'][0]['events'][0]['op']='SUM'
            with self.assertRaisesRegex(ValueError,'TP_DISAGREEMENT'):tp_routes('service',tp,rows)
            rows[-1]['calls'][0]['events'][0]['group']=list(tp[0]+tp[1])
            with self.assertRaisesRegex(ValueError,'GROUP'):tp_routes('service',tp,rows)
            with self.assertRaisesRegex(ValueError,'TP_RECEIPTS'):tp_routes('service',tp,rows[:-1])
