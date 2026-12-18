"""First routed W4A8 gate/up reader on the dedicated Qwen4 EP2 deployment.

Observe the original calls. No forward-time RPC, extra reduction or replay.
Keep the local source and destination counts separate until the controller
receives both engine reports. Never infer an active row from a padded size.
"""
import sys
from functools import partial
import threading

import torch

from fault_injection.b3.environment import fingerprint
from fault_injection.b3.quant import same
from fault_injection.b3.quant_squeeze import Span
from fault_injection.b3.quant_squeeze_v2 import SqueezeV2
from fault_injection.b3.service_dispatch_ops import checked_dispatch
from fault_injection.b3.service_expert_w13 import digest
from fault_injection.b3.service_moe import PREFIX
from fault_injection.b3.service_projection import require
from fault_injection.b3.service_projection_grouped import RoutedRows, ScaleRead
from fault_injection.b3.service_reader_bindings import GMM, GMM_GATE
from .service_ep_observer import widths, MODULES, GROUP, RUNNER

# Private bounded evidence for the short, dedicated test. No token IDs or weights.
MAX_STEPS=96
MAX_ROWS=4096


class GatherReads:
    """Read edges shared by the reference trace and EP persistent lease.

    The caller has to establish its actual dispatch and valid source rows.
    These checks do not by themselves establish a business hit.
    """
    def dispatch(self,args,kw,out):
        t=self.call
        inp=kw['token_dispatch_input']
        md=out.combine_metadata
        require('rows' not in t and inp.routing.expert_map is self.site.module.ascend_expert_map
                and not inp.routing.apply_router_weight_on_input and not inp.routing.global_redundant_expert_num
                and out.group_list_type==1 and out.dynamic_scale is not None,'EP_DISPATCH')
        original=inp.topk_weights.detach().cpu()
        ids=inp.topk_ids.detach().cpu()
        require(bits(original,t['weights']) and torch.equal(ids,t['ids']),'EP_SELECTOR_REWRITE')
        counts=out.group_list
        signed=md.expanded_row_idx.detach().cpu()
        sizes=counts.detach().cpu()
        # Check physical permutation for the complete allocation. None of
        # these positions counts as a business hit before the two-way join.
        plan=checked_dispatch(t['ids'],ids,signed,sizes,[Span('physical',0,len(ids))],
                              experts=self.site.experts,local_start=self.local[0])
        require(plan.local_end==self.local[-1]+1 and len(out.hidden_states)==ids.numel(),
                'EP_PHYSICAL_ROWS')
        masked=md.topk_weights.detach().cpu()
        local=(ids>=plan.local_start)&(ids<plan.local_end)
        require(torch.allclose(masked,original*local,rtol=0,atol=0,equal_nan=True),'EP_MASK')
        t.update(rows=RoutedRows(counts,counts.clone(),(),(),0,ids.numel()),md=md,signed=signed,
                 sizes=sizes.tolist(),packet=(out.hidden_states,out.dynamic_scale),masked=masked,
                 local=local, plan=plan)

    def gmm(self,fused,args,kw,out):
        t=self.call
        role='w13' if fused else 'w2'
        require(not args and 'projected' not in t and fused==('first' not in t),'EP_GMM_ORDER')
        # The W4A8 projection may overwrite its transient codes in place.
        # Check actual scale, weight, bias, group and packet references only.
        read=ScaleRead(t['rows'],self.spec,self.site.module,role,t['packet'],None)
        read.arguments(kw,fused)
        self.projected(fused,out)

    def projected(self,fused,out):
        t=self.call
        if fused:
            code,scale=out
            require(tuple(code.shape)==(t['rows'].total,self.site.local),'EP_W13_OUTPUT')
            t.update(first=True,packet=(code,scale))
        else:
            result,=out
            require(result.shape==(t['rows'].total,self.site.hidden) and result.dtype==torch.bfloat16,
                    'EP_W2_OUTPUT')
            t.update(projected=result)

    def unpermute(self,args,kw,out):
        t=self.call
        require(not args and 'back' not in t and same(kw['permuted_tokens'],t['projected'])
                and torch.equal(kw['sorted_indices'].detach().cpu(),t['signed'].abs()),
                'EP_RETURN_INDEX')
        probs=kw['probs'].detach().cpu()
        ref=t['masked'].to(torch.bfloat16)
        require(probs.shape==ref.shape and probs.dtype==ref.dtype,'EP_READ_WEIGHTS')
        bad=(~torch.isfinite(probs))|(probs!=ref)|((probs!=0)!=t['local'])
        t.update(back=out,bad_prob=bad.any(-1).nonzero().flatten().tolist())

    def combine(self,args,kw,out):
        t=self.call
        require(not args and kw['combine_metadata'] is t['md'] and same(kw['hidden_states'],t['projected'])
                and same(out,t['back']) and out.shape==(len(t['ids']),self.site.hidden),'EP_COMBINE')
        t.update(combined=out)


class ExpertScaleSession(GatherReads,SqueezeV2):
    def __init__(self,runner,target,ops,spec,*,measure):
        inv=target.inventory
        require(inv.runner is runner and inv.ops is ops and not measure and spec.mode=='weight_scale'
                and inv.placement and inv.targets[target.scope.name] is target,'EP_SCALE_SCOPE')
        self.setup(runner,target,ops,spec,measure)

    def first_site(self,inv):
        site,=inv.layers
        return site

    def setup(self,runner,target,ops,spec,measure):
        inv=target.inventory
        self._init_schedule(runner,target,ops,spec,measure)
        self.inv=inv
        self.site=self.first_site(inv)
        self.group=inv.identity['replica']
        self.dp=self.site.module.moe_config.dp_group
        self.local=inv.placement.slots[inv.placement.members.index(inv.identity['rank'])]
        self.call=None
        self.active=self.recovery_required=False
        self.failures=self.total=0
        self.records=[]

    def bind_layers(self):
        layer=self.inv.cache.model.get_submodule(self.inv.cache.prefix+'.'+str(self.site.layer))
        self._bind(layer.mlp,'forward',self.run)
        self._bind(self.site.module,'_select_experts',partial(self.observe,self.selection))

    def attach(self):
        from fault_injection.b3.service_qsa_input import _digest
        from vllm.distributed.parallel_state import get_dp_group
        require(not self.pins and self.site.fused and self.dp is get_dp_group()
                and list(self.dp.ranks)==self.group['dp'] and
                all(_digest(sys.modules.get(k))==MODULES[k] for k in (GROUP,RUNNER,'vllm.v1.worker.gpu.model_runner')),
                'EP_READER_STACK')
        self.inv.current(self.module.scope)
        self.check_pair()
        d=self.site.comm.token_dispatcher
        self.extra=sys.modules[PREFIX+'moe_comm_method']._EXTRA_CTX
        try:
            self.bind_layers()
            for obj,name,fn in (
                    (self.dp,'all_gather',self.gather),
                    (d,'token_dispatch',self.dispatch),
                    (torch.ops._C_ascend,GMM_GATE,partial(self.gmm,True)),
                    (self.ops,GMM,partial(self.gmm,False)),
                    (d,'token_combine',self.combine),
                    (self.ops,'npu_moe_token_unpermute',self.unpermute),
                    (self.dp,'reduce_scatter',self.scatter),
                    (self.site.comm,'finalize',self.finalize)):
                self._bind(obj,name,partial(self.observe,fn))
        except BaseException:
            self.detach()
            raise

    def detach(self):
        require(not self.active and self.call is None,'EP_READER_BUSY')
        super().detach()

    def fail(self,exc):
        if self.first_failure is None:
            self.first_failure=type(exc).__name__+' '+str(exc)[:120]
            self.failures+=1

    def observe(self,fn,base,*args,**kw):
        # A failed observation is recorded. A peer may already be in a
        # collective. The real operator must still run exactly once.
        result=base(*args,**kw)
        if self.thread==threading.get_ident() and not self.first_failure:
            try:
                fn(args,kw,result)
            except Exception as exc:
                self.fail(exc)
        return result

    def check_pair(self):
        self.persistent.pair.verify()

    def source(self,frame):
        return widths(frame,self.runner)

    def begin(self):
        self.persistent.reader(self.site.path,self.site.module)
        self.check_pair()

    def run(self,base,*args,**kw):
        if self.first_failure:
            return base(*args,**kw)
        if self.active:
            self.fail(ValueError('EP_NESTED_FORWARD'))
            return base(*args,**kw)
        self.active=True
        self.thread=threading.get_ident()
        self.steps+=1
        self.call={}
        try:
            try:
                frame=self.source(sys._getframe(1))
                require(self.steps<=MAX_STEPS and frame and not frame['profile']
                        and not self.extra.in_profile_run,'EP_SCHEDULE')
                self.call['frame']=frame
                self.begin()
            except Exception as exc:
                self.fail(exc)
            out=base(*args,**kw)
            if not self.first_failure:
                try:
                    self.finish(out)
                except Exception as exc:
                    self.fail(exc)
            return out
        finally:
            self.thread=self.call=None
            self.active=False

    def gather(self,args,kw,out):
        x=args[0] if args else kw['input_']
        if x.ndim!=2 or x.shape[1]!=self.site.experts:
            return
        t=self.call
        require('parts' not in t and len(x)>0 and len(out)==len(x)*2 and
                out.shape[1]==self.site.experts and list(self.dp.ranks)==self.group['dp'],
                'EP_GATHER')
        require(self.total+len(out)<=MAX_ROWS,'EP_RECEIPT_LIMIT')
        self.total+=len(out)
        parts=out.detach().cpu().chunk(2,0)
        t.update(scores=out,extent=len(x),part=digest(x),parts=[digest(v) for v in parts],
                 bad_scores=bad_rows(out.detach().cpu()))

    def selection(self,args,kw,out):
        t=self.call
        require('ids' not in t and self.extra.moe_comm_method is self.site.comm
                and same(kw.get('router_logits',args[0] if args else None),t['scores']),
                'EP_SELECTOR')
        weights,ids=out
        require(ids.shape==weights.shape==(2*t['extent'],self.site.k),'EP_SELECTED')
        t.update(ids=ids.detach().cpu(),weights=weights.detach().cpu())

    def scatter(self,args,kw,out):
        t=self.call
        value=args[0] if args else kw['input_']
        dim=args[1] if len(args)>1 else kw.get('dim',0)
        require('receive' not in t and dim==0 and same(value,t['combined']) and
                list(self.dp.ranks)==self.group['dp'] and out.shape==(t['extent'],self.site.hidden),
                'EP_REDUCE_SCATTER')
        t.update(receive=out,bad_input=bad_rows(value.detach().cpu()))

    def finalize(self,args,kw,out):
        t=self.call
        n=t['frame']['total']
        require(not args and 'final' not in t and kw['reduce_results'] is True
                and same(kw['hidden_states'],t['combined']) and n>0 and n<=t['extent']
                and same(out,t['receive'][:n]),'EP_LOCAL_CROP')
        t.update(final=out,bad_output=bad_rows(out.detach().cpu()))

    def finish(self,out):
        t=self.call
        self.check_pair()
        require(tuple(out.shape)==tuple(t['final'].shape) and
                self.extra.moe_comm_method is self.site.comm,'EP_LOCAL_MLP')
        data={key:t[key] for key in ('frame','extent','part','parts','sizes','bad_scores',
                                     'bad_prob','bad_input','bad_output')}
        data.update(step=self.steps,ids=t['ids'].tolist(),expanded=t['signed'].tolist(),
                    order=fingerprint(t['plan'].local_order),calls=['w13','w2','combine','reduce_scatter'],
                    returned=len(t['final']))
        self.records.append(data)
        self.completed+=1

    def report(self):
        return dict(ticket=self.module.scope.ticket,placement=self.inv.placement.identity,
                    first_failure=self.first_failure,steps=self.steps,completed_steps=self.completed,
                    open_step=self.active,recovery_required=self.recovery_required,pins=len(self.pins),rejected=0,
                    idle=not self.pins and not self.active and self.call is None and self.thread is None,
                    attempts=dict(attempts=self.failures,hits=0,consumed=0,skips=0,failed=self.failures),
                    pending_join=True,records=list(self.records))


def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def bad_rows(cpu):
    return (~torch.isfinite(cpu)).any(-1).nonzero().flatten().tolist()
