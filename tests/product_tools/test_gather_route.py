"""Installed adapter checks with real CPU tensor operations and simulated collectives."""
from copy import deepcopy
from types import SimpleNamespace as NS
import json
import unittest

import torch

from dcatpfi_tools.service_ep_route import GatherRoute, review_routes
from fault_injection.b3.environment import fingerprint
from fault_injection.b3.service_catalogue import OVERFLOW_NAME, ROUTING_NAME
from fault_injection.b3.service_expert_ownership import Placement
from tools.service_validation.q4_schedule_review import sources, _permutation

OP=fingerprint(('boot','operation',7))


def local(group,i,rows,name,*,limit=4096):
    rank=group.members[i]
    engine,shard=divmod(i,2)
    team=group.tp[engine]
    dp=[team[shard] for team in group.tp]
    idx=group.ep.index(rank)
    replica=dict(profile='q4',run=group.service,rank=rank,engine=engine,tp=list(team),
                 ep=list(group.ep),dp=dp,world=list(group.world),worker_rank=shard)
    identity=dict(rank=rank,boot=group.boots[i],replica=replica,profile='q4',tp=list(team),
                  ep=list(group.ep),capacity=32,runtime=dict(capacity=32,max_batched_tokens=limit))
    frames=[rows[j]['frame'] for j in (shard,shard+2)]
    f=frames[engine]
    tokens=[(key,0,4095+j) for key,n in zip(f['requests'],f['counts'],strict=True) for j in range(n)]
    if f['dummy']:
        tokens=[None]*f['total']
    else:
        tokens.extend([None]*(f['total']-len(tokens)))
    col=NS(ranks=dp,rank_in_group=engine)
    cfg=NS(dp_group=col,dp_size=2,dp_rank=engine,tp_size=1,tp_rank=0,ep_size=4,ep_rank=idx,
           sp_size=1,is_sequence_parallel=False,pcp_size=1,num_local_experts=64)
    mapping=torch.full((256,),-1)
    mapping[64*idx:64*(idx+1)]=torch.arange(64)
    module=NS(router=NS(eplb_state=None),moe_config=cfg,ascend_expert_map=mapping,
              global_redundant_expert_num=0,apply_router_weight_on_input=False)
    for role,k in [('w13',8),('w2',4)]:
        setattr(module,role+'_weight',torch.ones(64,k,1,dtype=torch.int32))
        setattr(module,role+'_weight_scale',torch.ones(64,2,dtype=torch.int64))
        setattr(module,role+'_scale_bias',torch.zeros(64,2))
    site=NS(module=module,fused=True,k=8,hidden=8,local=4,layer=0,experts=256,comm=NS(token_dispatcher=NS()))
    ctx=NS(moe_comm_type=NS(name='ALLGATHER'),moe_comm_method=site.comm,in_profile_run=False)
    extent=max(x['total'] for x in frames)
    return GatherRoute(identity,site,ctx,frames=frames,tokens=tokens,extent=extent,
            layer=0,step=3,name=name,operation=OP)


def execute(h,alter=None):
    n=h.extent
    m=h.site.module
    i=h.group['engine']
    x=torch.zeros(2*n,256)
    for j,f in enumerate(h.frames):
        segment=x[j*n:j*n+f['total']]
        if f['dummy']:
            segment.fill_(float('nan'))
        else:
            segment.copy_(torch.linspace(-2,-0.1,256))
            segment[:,[0,1,64,65,128,129,192,193]]=torch.linspace(5,4.1,8)
    if alter=='bad_active':
        x[h.active[0],0]=float('nan')
    padded=x.chunk(2)[i].clone()
    gate=padded[:h.local_rows].clone()
    if alter=='gate':
        gate[0,1]=100
    if alter=='branch':
        h.context.moe_comm_type.name='MC2'
    if alter=='hash':
        m.router.hash=True
    actual=h.scores(gate=gate,padded=padded,column=h.dp,gathered=x,selector=x,router=m.router)
    scores,logical=actual.topk(8)
    probs=scores.softmax(dim=1)
    h.selected(actual,probs,logical.int())
    expanded,sizes=_permutation(logical,h.local[0])
    masked=probs*(m.ascend_expert_map[logical]>=0)
    md=NS(topk_weights=masked,expanded_row_idx=expanded.int())
    dispatch=NS(routing=NS(expert_map=m.ascend_expert_map,
                apply_router_weight_on_input=False,global_redundant_expert_num=0),
                topk_weights=probs,topk_ids=logical)
    q=torch.ones(logical.numel(),8,dtype=torch.int8)
    s=torch.ones(len(q))
    result=NS(combine_metadata=md,group_list_type=1,group_list=sizes,dynamic_scale=s,hidden_states=q)
    if alter=='dispatch':
        md.expanded_row_idx.fill_(0)
    h.dispatch_output(h.dispatcher,dispatch,result)
    a=dict(group_list=sizes,group_list_type=1,weight=[m.w13_weight],weight_scale=[m.w13_weight_scale],
           weight_assist_matrix=[m.w13_scale_bias],dequant_mode=0,x=q,x_scale=s)
    h.projection_input(True,a)
    code,scale=torch.ones(len(q),4,dtype=torch.int8),torch.ones(len(q))
    h.projection_output(True,a,(code,scale))
    b=dict(group_list=sizes,group_list_type=1,weight=[m.w2_weight],bias=[m.w2_scale_bias],
           scale=[m.w2_weight_scale],split_item=2,group_type=0,output_dtype=torch.bfloat16,
           x=[code],per_token_scale=[scale])
    if alter=='scale':
        b['scale']=[m.w2_weight_scale.clone()]
    h.projection_input(False,b)
    out=torch.full((len(q),8),float(h.topology['ep_rank']+1),dtype=torch.bfloat16)
    h.projection_output(False,b,[out])
    h.combine_input(h.dispatcher,out,md)
    before=masked.bfloat16()
    args=dict(permuted_tokens=out,probs=before,sorted_indices=md.expanded_row_idx.abs())
    if alter=='payload':
        bad=torch.isnan(before)
        before.view(torch.int16)[bad]=0x7fc1
    elif alter=='prob_active':
        before[h.active[0],0]+=0.5
    elif alter=='prob_index':
        args['sorted_indices'][0]+=1
    elif alter=='prob_hidden':
        args['permuted_tokens']=out.clone()
    args['probs']=h.probabilities(args)
    if alter=='operand':
        args['probs']=before
    combined=(out[args['sorted_indices'].long()].reshape(2*n,8,8)*args['probs'][:,:,None]).sum(1)
    h.unpermuted(args,combined)
    h.combined(h.dispatcher,dict(combine_metadata=md,hidden_states=out),combined)
    h.before_scatter(h.dp,combined,0)
    return combined


def cycle(counts=((2,1), (1,)),name=OVERFLOW_NAME,*,limit=4096,pad=False):
    owners,_,rows=sources(counts)
    if pad:
        for row in rows:
            f=row['frame']
            if not f['dummy'] and f['total']%2:
                valid=f['total']
                f.update(total=valid+1,runner_extent=dict(valid=valid,physical=valid+1,padding=1,
                                                         mask='valid_prefix',tp_width=2))
    handles=[local(owners,i,rows,name,limit=limit) for i in range(4)]
    parts=[execute(h) for h in handles]
    records=[]
    for i,h in enumerate(handles):
        e,j=divmod(i,2)
        result=(parts[j]+parts[j+2]).chunk(2)[e].clone()
        h.after_scatter(h.dp,result)
        crop=result[:h.local_rows]
        shared=torch.ones_like(crop)
        send=shared+crop
        team=NS(ranks=h.tp,rank_in_group=j)
        h.before_tp_sum(team,shared=shared,add_args=(shared,crop),add_result=send,value=send,foreach=False)
    for i,h in enumerate(handles):
        first=2*(i//2)
        a,b=handles[first:first+2]
        crop=h.call['routed']
        read=(1+a.call['routed'])+(1+b.call['routed'])
        h.after_tp_sum(h.call['tp'],read,read)
    for h in handles:
        crop=h.call['routed']
        records.append(h.finish(crop,crop))
    placement=Placement.contiguous(epoch=OP,members=owners.ep,experts=256)
    return owners,placement,json.loads(json.dumps(records))


def audit(args,name=OVERFLOW_NAME,op=OP):
    return review_routes(*args,operation=op,layer=0,step=3,name=name,k=8)


class GatherRouteTest(unittest.TestCase):
    def test_wide_return_capture_and_in_place_sum(self):
        """Use the actual hidden width without allocating a full MoE dispatch."""
        from hashlib import sha256
        from dcatpfi_tools.service_ep_gather_return import capture,check_sum
        from fault_injection.b3.service_tp_trace import sample
        width=2048
        for rows,strided in ((4096,False),(4098,True),(8192,False)):
            with self.subTest(rows=rows,strided=strided):
                # The strided source has a nonzero offset and a guard word
                # at both ends of each row. Neither belongs in the digest.
                storage=torch.full((rows,width+2*int(strided)),-99.,dtype=torch.bfloat16)
                value=storage[:,1:-1] if strided else storage
                self.assertEqual(value.is_contiguous(),not strided)
                value.fill_(-0.5)
                coords=[divmod(i*(value.numel()-1)//63,width) for i in range(64)]
                for i,(r,c) in enumerate(coords):
                    value[r,c]=i+1
                raw=value.view(torch.int16).numpy()
                expected=sha256()
                for start in range(0,rows,127):
                    expected.update(raw[start:start+127].tobytes())
                before=capture(value)
                self.assertEqual(before,dict(shape=[rows,width],sha256=expected.hexdigest(),
                                             words=[int(raw[index]) for index in coords]))
                if rows==4096:
                    old=sample(value)
                    self.assertEqual(before,{k:old[k] for k in before})
                else:
                    # Row 38 retains its own independent TP observer limit.
                    with self.assertRaisesRegex(ValueError,'TP_SIZE'):
                        sample(value)
                address=value.data_ptr()
                value.add_(value)
                after=capture(value)
                self.assertEqual(address,value.data_ptr())
                self.assertNotEqual(before['sha256'],after['sha256'])
                self.assertEqual(after['words'],[int(raw[index]) for index in coords])
                source=[True]*rows
                self.assertEqual(check_sum(before,before,after,source),64)
                changed=dict(after,words=after['words'][:-1]+[0])
                with self.assertRaisesRegex(ValueError,'EP_SUM_VALUE'):
                    check_sum(before,before,changed,source)
                source[-1]=None
                self.assertEqual(check_sum(before,before,changed,source),63)
                if strided:
                    self.assertTrue((storage[:,[0,-1]]==-99).all())
                del value,storage,raw

    def test_wide_return_bounds(self):
        from unittest.mock import patch
        from dcatpfi_tools.service_ep_gather_return import capture,check_sum
        width=2048
        # An expanded CPU view probes the bound without a 64 MiB fixture.
        zeros=torch.zeros(1,width,dtype=torch.bfloat16)
        rows=(32<<20)//width
        native_numpy=torch.Tensor.numpy
        def bounded_array(tensor,*args,**kwargs):
            self.assertLessEqual(tensor.numel()*tensor.element_size(),(8<<20)*zeros.element_size())
            return native_numpy(tensor,*args,**kwargs)
        with patch.object(torch.Tensor,'numpy',bounded_array):
            receipt=capture(zeros.expand(rows,-1))
        self.assertEqual(check_sum(receipt,receipt,receipt,[True]*rows),64)
        with self.assertRaises(ValueError):
            capture(zeros.expand(rows+1,-1))
        wider=dict(receipt,shape=[rows+1,width])
        with self.assertRaisesRegex(ValueError,'EP_SUM_EXTENT'):
            check_sum(wider,wider,wider,[True]*(rows+1))
        tiny=torch.arange(21,dtype=torch.float32).to(torch.bfloat16).reshape(7,3).T
        self.assertEqual(capture(tiny)['words'],tiny.contiguous().view(torch.int16).flatten().tolist())

    def test_dynamic_engine_budget_and_physical_crop(self):
        from dcatpfi_tools.service_ep_scale import step_layout
        owners,_,rows=sources(((1,),()))
        for limit in (4096,8192):
            h=local(owners,1,rows,ROUTING_NAME,limit=limit)
            for n in (2049,limit-1,limit):
                w=n+n%2
                f=dict(h.frames[0],total=w,counts=[n])
                if n!=w:
                    f.update(runner_extent=dict(valid=n,physical=w,padding=1,
                                                 mask='valid_prefix',tp_width=2))
                values=torch.empty((2*w,256))
                self.assertEqual(step_layout(h.binding,h.site,w,frames=[f,h.frames[1]],
                                            gathered=values),limit)
                with self.assertRaisesRegex(ValueError,'EP_GATHER_LAYOUT'):
                    step_layout(h.binding,h.site,w,gathered=values[:-1])
            with self.assertRaisesRegex(ValueError,'EP_ENGINE_BUDGET'):
                step_layout(h.binding,h.site,limit+1)
            h.binding['runtime']['max_batched_tokens']=None
            with self.assertRaisesRegex(ValueError,'EP_ENGINE_BUDGET'):
                step_layout(h.binding,h.site,1)
        for name in (OVERFLOW_NAME,ROUTING_NAME):
            result=cycle(((3,), (1,4)),name,pad=True)
            report=audit(result,name)
            self.assertEqual(report['total'],64)
            self.assertEqual(report['valid_by_engine'],[3,5])
            item=result[-1][0]
            self.assertIsNone(item['source'][-1])
            item['runner_extent']=None
            item['observation']=fingerprint({k:v for k,v in item.items() if k!='observation'})
            with self.assertRaisesRegex(ValueError,'EP_GATHER_PAD_PROOF'):
                audit(result,name)

    def test_prefill_beyond_old_column_limit(self):
        result=cycle(((2049,),()),ROUTING_NAME,limit=4096,pad=True)
        report=audit(result,ROUTING_NAME)
        self.assertEqual((report['total'],report['changed']),(2049*8,2049))
        self.assertTrue(report['tp_reduction_observed'])
        self.assertTrue(all(len(r['score_rows'])==4100 for r in result[2]))
        self.assertGreater(report['remote_to_idle'],0)

    def test_only_dummy_nan_encoding_can_differ(self):
        from dcatpfi_tools.service_ep_route import merge_operand
        masked=torch.tensor([[float('nan'),0.0],[0.,0.5]])
        p=masked.bfloat16()
        p.view(torch.int16)[0,0]=0x7fc1
        _,cast=merge_operand(p,masked,[1])
        self.assertEqual(cast['nan_payload_rows'],[0])
        self.assertEqual(cast['nan_payload_count'],1)
        with self.assertRaisesRegex(ValueError,'EP_ROUTE_PROB_NONFINITE'):
            merge_operand(p,masked,[0])
        for i,j,x in ((0,0,0.),(0,0,float('inf')),(0,1,-0.),(1,0,-0.),(1,1,0.50390625)):
            v=p.clone()
            v[i,j]=x
            with self.subTest(i=i,j=j,x=x),self.assertRaisesRegex(ValueError,'EP_ROUTE_PROB_'):
                merge_operand(v,masked,[1])
        owners,_,rows=sources(((),(2,3)))
        for name in (OVERFLOW_NAME,ROUTING_NAME):
            h=local(owners,1,rows,name)
            execute(h,'payload')
            self.assertTrue(h.record['weight_cast']['nan_payload_rows'])
            self.assertTrue(h.record['bad_prob'])
            self.assertTrue(torch.equal(h.call['before'][0].view(torch.int16),
                                        h.call['actual'][0].view(torch.int16)))

    def test_reversed_order_idle_remote_and_tp_duplicates(self):
        args=cycle(((),(2,3)))
        r=audit(args)
        self.assertEqual((r['total'],r['changed'],r['remote_to_idle']),(40,4,20))
        self.assertTrue(r['tp_reduction_observed'] and r['dp_sum_words']>0)
        # EP slot 0 belongs to the local dummy side. Dispatch dropped rows
        # 5..8, preserving row 9 (the first actual dispatch to expert 0).
        self.assertEqual(args[2][1]['omitted'],[[i,0] for i in range(5,9)])
        self.assertFalse(r['final_effect_proven'])

    def test_domain(self):
        for a,b in ((1,0),(1,1),(8,0),(4,4),(7,1),(0,0)):
            args=cycle(((1,)*a,(1,)*b))
            r=audit(args)
            self.assertEqual((r['total'],r['changed']),((a+b)*8,max(0,a+b-1)))
            if not a+b:
                self.assertEqual(r['reason'],'NO_ACTIVE_ROUTES')

    def test_router_rounding_is_not_topk_change_proof(self):
        args=cycle(name=ROUTING_NAME)
        r=audit(args,ROUTING_NAME)
        self.assertEqual(r['changed'],4)
        self.assertFalse(r['selection_change_proven'])
        with self.assertRaises(ValueError):
            audit(args)

    def test_incomplete_or_cross_generation(self):
        args=cycle()
        with self.assertRaises(ValueError):
            audit(args,op=fingerprint('next'))
        with self.assertRaises(ValueError):
            audit((*args[:2],args[2][:-1]))
        for key,val in (('tp',[5,11]),('boot',fingerprint('other')),('step',4),
                        ('omitted',[]),('valid_by_engine',[1,3]),('before_scores',OP),
                        ('selected_weights',OP),('returned',[None]),('bad_prob',[0])):
            with self.subTest(field=key), self.assertRaises(ValueError):
                now=deepcopy(args)
                record=now[2][1]
                record.pop('observation')
                record[key]=val
                record['observation']=fingerprint(record)
                audit(now)

    def test_reject_changed_reader_path_or_operand(self):
        owners,_,rows=sources(((2,1),(1,)))
        for alter in ('gate','bad_active','branch','hash','dispatch','scale','operand','prob_active','prob_index','prob_hidden'):
            with self.subTest(alter=alter), self.assertRaises(ValueError):
                execute(local(owners,1,rows,OVERFLOW_NAME),alter)
        h=local(owners,1,rows,OVERFLOW_NAME)
        execute(h)
        with self.assertRaises(ValueError):
            execute(h)
