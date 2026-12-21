"""First routed W4A8 gate/up reader on the dedicated Qwen4 EP2 deployment.

Observe the original calls. No forward-time RPC, extra reduction or replay.
Keep the local source and destination counts separate until the controller
receives both engine reports. Never infer an active row from a padded size.
"""
import os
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
from .service_ep_observer import MODULES, GROUP, RUNNER

# Bound the per-step FP32 score copy and top-k working set, independently
# of the service lifetime, retained trace and concurrent request count.
SCORE_WORK_BYTES=64 << 20


def local_extent(budget,width,valid,physical):
    require(all(type(x) is int and x>0 for x in (budget,width,physical)) and
            type(valid) is int and 0<=valid<=min(budget,physical) and
            (not valid or physical in (valid,((valid+width-1)//width)*width)) and
            physical<=((budget+width-1)//width)*width,'EP_ENGINE_BUDGET')


def step_layout(identity,site,extent,*,frames=(),gathered=None):
    """One DP score column. The expert's internal TP may have width one."""
    from fault_injection.b3.service_expert_join import valid_rows
    group=identity['replica']
    dp=group['dp']
    width=len(group['tp'])
    limit=identity['runtime'].get('max_batched_tokens')
    require(len(set(dp))==len(dp)==2 and list(site.module.moe_config.dp_group.ranks)==list(dp)
            and group['rank'] in dp and (not frames or len(frames)==len(dp)),'EP_BUDGET_MEMBERS')
    local_extent(limit,width,0,extent)
    for f in frames:
        local_extent(limit,width,valid_rows(f),f['total'])
        require(f['total']<=extent and f.get('runner_extent',{}).get('tp_width',width)==width,
                'EP_ENGINE_WIDTH')
    rows=len(dp)*extent
    require(site.experts>0 and 0<site.k<=site.experts and
            rows*(4*site.experts+16*site.k)<=SCORE_WORK_BYTES,'EP_SCORE_WORKSPACE')
    if gathered is not None:
        require(gathered.shape==(rows,site.experts) and gathered.is_floating_point()
                and gathered.element_size()<=4,'EP_GATHER_LAYOUT')
    return limit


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
        from fault_injection.b3.service_expert_scale_write import OwnerWrites
        owner=getattr(self,'persistent',None)
        linked=isinstance(owner,OwnerWrites)
        read=ScaleRead(t['rows'],self.spec,self.site.module,role,t['packet'],None,observe_only=linked)
        read.arguments(kw,fused)
        if linked:
            require(self.site.layer in owner.by_layer and self.spec==owner.by_layer[self.site.layer].spec,
                    'EP_READER_VARIANT')
            # arguments() proved exactly which weight, scale view and bias
            # the operator received. Join them to this owner's applied pin.
            receipt=owner.observe(self.site.layer,self.site.module,role,
                        [read.weight],[read.scale],fused=fused,bias=[read.bias])
        self.projected(fused,out)
        if linked:
            t.setdefault('physical_reads',[]).append(receipt)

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

    def check_scope(self):
        self.inv.current(self.module.scope)

    def attach(self):
        from fault_injection.b3.service_qsa_input import _digest
        from vllm.distributed.parallel_state import get_dp_group
        require(not self.pins and self.site.fused and self.dp is get_dp_group()
                and list(self.dp.ranks)==self.group['dp'] and
                all(_digest(sys.modules.get(k))==MODULES[k] for k in (GROUP,RUNNER,'vllm.v1.worker.gpu.model_runner')),
                'EP_READER_STACK')
        self.check_scope()
        self.check_pair()
        d=self.site.comm.token_dispatcher
        self.extra=sys.modules[PREFIX+'moe_comm_method']._EXTRA_CTX
        self._start_streams()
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
        if getattr(self,'account_pages',None) is not None:
            self.account_pages.close()
            self.account_pages=None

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
        from .service_ep_frames import frame_for
        return frame_for(frame,self.runner,capacity=self.inv.identity['capacity'])

    def _start_streams(self):
        from pathlib import Path
        from fault_injection.b3.service_expert_join import Stream
        from .service_ep_temporary import StepPages
        identity=self.inv.identity
        detail=os.getenv('DCAT_EP_DETAIL')=='acceptance'
        generation=getattr(self,'epoch',None) or getattr(self,'decision',None) or self.module.scope.ticket
        budget=identity['runtime'].get('max_batched_tokens')
        require(type(budget) is int and budget>0,'EP_ENGINE_BUDGET')
        self.streams=[Stream(identity['rank'],self.group['dp'],self.inv.placement,detail,
                             generation=generation,budget=budget)
                      for _ in getattr(self,'sites',(self.site,))]
        # PacketSession already exchanges the two scheduler axes. Persistent
        # readers need them too: an idle rank may own remote business rows.
        self.account_pages=None
        if getattr(self,'pages',None) is None:
            if hasattr(self,'decision'):
                epoch=fingerprint([self.group['run'],self.decision,self.inv.placement.identity])
            else:
                from .service_dedicated_worker import environment
                from .service_dedicated_gate import read_record
                hold=read_record(environment()/'hold')
                require(hold['key'][0]==self.group['run']==hold['service'] and
                        hold['key'][-1]==self.module.scope.name and hold['action']=='enable'
                        and hold['stage']=='applied' and hold['operation'],'EP_STREAM_HOLD')
                epoch=fingerprint([hold['key'],hold['operation'],self.inv.placement.identity])
            cap=identity['capacity']
            require(identity['runtime']['capacity']==cap,'EP_SOURCE_CAPACITY')
            self.account_pages=StepPages(Path('/dev/shm'),epoch,self.group['dp'],identity['rank'],capacity=cap)

    def _finish_stream(self):
        t=self.call
        index=getattr(self,'cursor',0)
        stream=self.streams[index]
        require(len(self.records)==stream.state['retained']+1 and
                self.steps==self.completed,'EP_STREAM_FINISH')
        plan=t.get('plan')
        if plan is None:
            plan=t['route'].plan
        if not stream.complete(self.records[-1],t['frames'],plan,self.steps):
            self.records.pop()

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
                require(frame and not frame['profile']
                        and not self.extra.in_profile_run,'EP_SCHEDULE')
                self.call['frame']=frame
                if getattr(self,'account_pages',None) is not None:
                    self.account_pages.publish(self.steps,frame)
                self.begin()
            except Exception as exc:
                self.fail(exc)
            out=base(*args,**kw)
            if not self.first_failure:
                try:
                    self.finish(out)
                    self._finish_stream()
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
        step_layout(self.inv.identity,self.site,len(x),gathered=out)
        self.total+=len(out)
        cpu=out.detach().cpu()
        parts=cpu.chunk(2,0)
        if getattr(self,'account_pages',None) is not None:
            t['frames'],_,_=self.account_pages.consume(self.steps,t['frame'],len(x))
            step_layout(self.inv.identity,self.site,len(x),frames=t['frames'])
        t.update(scores=out,extent=len(x),part=digest(x),parts=[digest(v) for v in parts],
                 bad_scores=bad_rows(cpu))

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
        if 'physical_reads' in t:
            require([r['role'] for r in t['physical_reads']]==['w13','w2'],'EP_READ_INCOMPLETE')
            from fault_injection.b3.service_expert_join import read_link
            data['physical_reads']=t['physical_reads']
            data['read_link']=read_link(data)
        self.records.append(data)
        self.completed+=1

    def report(self):
        return dict(ticket=self.module.scope.ticket,placement=self.inv.placement.identity,
                    first_failure=self.first_failure,steps=self.steps,completed_steps=self.completed,
                    open_step=self.active,recovery_required=self.recovery_required,pins=len(self.pins),rejected=0,
                    idle=not self.pins and not self.active and self.call is None and self.thread is None,
                    attempts=dict(attempts=self.failures,hits=0,consumed=0,skips=0,failed=self.failures),
                    pending_join=True,records=list(self.records),
                    **self.stream_report())

    def stream_report(self):
        if not hasattr(self,'streams'):
            return {}
        states=[s.snapshot() for s in self.streams]
        return dict(stream=states if getattr(self,'layer_scope',False) else states[0],
                    retained_steps=len(self.records),sample_complete=len(self.records)==self.completed)


def bits(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and torch.equal(
        a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def bad_rows(cpu):
    return (~torch.isfinite(cpu)).any(-1).nonzero().flatten().tolist()

class LayerHooks:
    """One hook per MLP, one shared dispatcher, restore the site cursor."""

    def bind_layers(self):
        for index, site in enumerate(self.sites):
            layer = self.inv.cache.model.get_submodule(self.inv.cache.prefix+'.'+str(site.layer))
            self._bind(layer.mlp, 'forward', partial(self.visit, index))
            self._bind(site.module, '_select_experts', partial(self.observe, partial(self.select, site)))

    def visit(self, index, base, *args, **kw):
        if self.first_failure or self.active or self.cursor != index:
            if not self.first_failure:
                self.fail(ValueError('EP_LAYER_ORDER'))
            return base(*args, **kw)
        self.site = self.sites[index]
        self.records = self.tracks[index]
        self.total = self.totals[index]
        self.steps = self.completed = getattr(self,'rounds',0)
        from .service_ep_frames import STEP_AXIS
        if index==0:
            self._axis={}
        token=STEP_AXIS.set(self._axis)
        try:
            result = super().run(base, *args, **kw)
        finally:
            STEP_AXIS.reset(token)
            if self.first_failure or index+1==len(self.sites) or sys.exc_info()[0] is not None:
                self._axis.clear()
        self.totals[index] = self.total
        if not self.first_failure:
            self.cursor = (index + 1) % len(self.sites)
            if self.cursor == 0:
                self.rounds = getattr(self,'rounds',0)+1
        return result


class PhysicalSession(LayerHooks,ExpertScaleSession):
    """Read only. No control, weight modification or recovery authority.

    Bind all selected W4 sites once, using the same audited call chain as
    transient projections. A complete write ballot is needed before attach.
    """
    layer_scope=True

    def __init__(self,owner,inventory,applied):
        from fault_injection.b3.service_expert_scale_write import OwnerWrites
        from fault_injection.b3.service_expert_binding import Inventory
        require(isinstance(owner,OwnerWrites) and isinstance(inventory,Inventory)
                and owner.phase=='applied' and inventory.runner is owner.runner
                and inventory.identity is owner.identity and inventory.cache is owner.cache
                and inventory.adapter is type(self) and not inventory.targets,'EP_LINK_SCOPE')
        group=owner._review
        proof=owner.confirm(applied)
        require(inventory.placement==group.gather_placement() and owner.ballot==proof['ballot']
                and len(set(inventory.identity['ep']))==2 and
                inventory.identity['replica']['dp']==[x[0] for x in group.bindings],
                'EP_LINK_PLACEMENT')
        self.sites=tuple(s for s in inventory.layers if s.layer in owner.by_layer)
        require([s.layer for s in self.sites]==list(owner.by_layer) and self.sites,'EP_LINK_LAYERS')
        first=owner.by_layer[self.sites[0].layer]
        self._init_schedule(owner.runner,None,inventory.ops,first.spec,False)
        self.inv=inventory
        self.group=inventory.identity['replica']
        self.site=self.sites[0]
        self.dp=self.site.module.moe_config.dp_group
        self.local=inventory.placement.slots[inventory.placement.members.index(owner.rank)]
        self.persistent=owner
        self.decision=proof['ballot']
        self._installed_hooks=None
        self.call=None
        self.active=False
        self.first_failure=None
        self.failures=self.total=self.cursor=0
        self.records=[]
        self.tracks=[[] for s in self.sites]
        self.totals=[0 for s in self.sites]
        require(all(s.fused and s.comm is self.site.comm and s.k==group.gather[2]
                    and s.module.moe_config.dp_group is self.dp
                    and owner.by_layer[s.layer].pin.methods[0] is s.module
                    and owner.by_layer[s.layer].spec==self.spec for s in self.sites),
                'EP_LINK_SITE')

    def check_scope(self):
        require(self.persistent._review.restart_key is not None,'EP_STOP_NOT_DECLARED')
        self.inv.check_observer()
        require(not self.first_failure and not any(self.tracks),'EP_READER_REUSE')

    def check_pair(self):
        owner=self.persistent
        require(owner.phase=='applied' and owner.ballot==self.decision and
                owner.by_layer[self.site.layer].pin.methods[0] is self.site.module,
                'EP_LINK_GENERATION')

    def begin(self):
        self.check_pair()

    def select(self,site,args,kw,out):
        require(self.site is site and self.site.module is
                self.persistent.by_layer[site.layer].pin.methods[0],'EP_LINK_SELECTOR')
        self.selection(args,kw,out)

    def attach(self):
        require(self._installed_hooks is None,'EP_READER_REUSE')
        super().attach()
        self._installed_hooks=tuple(self.pins)

    def stop(self,ctx,operation):
        """Called only after the controller has gated and drained the service.

        Remove our own observers, then re-read the in-scope fields and
        protected siblings. Never release traffic or claim byte recovery.
        """
        owner=self.persistent
        group=owner._review
        group.check_stop(ctx,operation)
        require(owner.phase=='applied' and self.decision==owner.ballot
                and self.pins and not self.active and self.call is None,'EP_STOP_BUSY')
        try:
            require(self._installed_hooks and len(self.pins)==len(self._installed_hooks)
                    and all(a is b for a,b in zip(self.pins,self._installed_hooks,strict=True)),
                    'EP_STOP_HOOK_ROSTER')
            torch.npu.synchronize()
            self.detach()
            require(not self.pins,'EP_STOP_HOOKS')
            # Re-read actual storage, never substitute the earlier proposal
            # or initial post-write observation for the terminal measurement.
            measured=owner.verify()
            torch.npu.synchronize()
            receipt=group.stop_record(measured,ctx=ctx,operation=operation)
            self._installed_hooks=()
            owner.phase='restart_pending'
            return receipt
        except BaseException:
            owner.phase='uncertain'
            raise

    def report(self):
        owner=self.persistent
        require(not self.first_failure and not self.active and self.call is None
                and not self.cursor and not self.thread and owner.phase=='applied'
                and self.decision==owner.ballot and len(set(map(len,self.tracks)))==1,
                'EP_LINK_INCOMPLETE')
        count=getattr(self,'rounds',0)
        return [dict(placement=self.inv.placement.identity,rank=owner.rank,boot=owner.boot,
                     group=owner.group,decision=self.decision,layer=site.layer,
                     steps=count,completed_steps=count,pending_join=True,
                     open_step=False,first_failure=None,records=list(records),
                     **(dict(stream=self.streams[i].snapshot()) if hasattr(self,'streams') else {}))
                for i,(site,records) in enumerate(zip(self.sites,self.tracks,strict=True))]
