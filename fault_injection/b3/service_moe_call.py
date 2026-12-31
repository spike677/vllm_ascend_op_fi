"""Follow a single real MoE invocation through dispatch, inverse permutation and finalize."""
import hashlib
import sys

import torch

from .quant import same
from .quant_squeeze_v2 import _hash, require
from .service_dispatch_ops import active_overflow, checked_dispatch, quantize_scores
from .bindings.combine import match_weights, selected_rows
from .service_moe import PREFIX, owning_range
from .service_prepared_text import TextOperand


class DispatchProof:
    """Commit each completed selection. Retain counts per expert, never request history."""
    def __init__(self):
        self.trace=hashlib.sha256()
        self.calls=self.changed=self.owned=self.zero=0
        self.eligible={}
        self.local=None
        self.first={}
        self.reduction={}
        self.fused_readers={}
        self.permutation={}

    def permutation_proof(self,plan,changed):
        # A single chain a -> b -> c with a != c disproves self-inversion.
        # Keep only slot indices and counts, never the dispatch tensor.
        order,k=plan.local_order,plan.width
        for dest,(i,j) in enumerate(order):
            src=i*k+j
            r,s=order[src]
            first=r*k+s
            if first!=dest:
                p=self.permutation
                p.setdefault('witness',dict(slot=first,destination=src,next_destination=dest,slots=len(order)))
                p['calls']=p.get('calls',0)+1
                p['changed']=p.get('changed',0)+int(changed)
                break

    def record(self,step,capacity):
        plan=step['plan']
        local=(plan.local_start,plan.local_end)
        require(self.local in (None,local),'MOE_OWNERSHIP_DRIFT')
        self.local=local
        m=step['metrics']
        # Exclude padding and local permutations. Members with complementary expert
        # ranges must agree on the same ordered logical top-k and physical mapping.
        routed=tuple(plan.logical[i] for i in plan.valid)
        if 'fused_reader' in m:
            reader=m['fused_reader']
            self.fused_readers[reader]=self.fused_readers.get(reader,0)+1
        if 'k_segments' in m:
            require(not capacity and len(routed)==m['valid_rows'] and
                    self.reduction.setdefault('k_segments',m['k_segments'])==m['k_segments'],
                    'MOE_ROUTER_REDUCTION')
            for key in ('valid_rows','changed_rows','order_delta','native_vs_forward','raw_topk_set_delta'):
                self.reduction[key]=self.reduction.get(key,0)+m[key]
        if capacity:
            expert=m['physical']
            require(m['owned']==(local[0]<=expert<local[1]),'MOE_WRONG_OWNER')
            over=m['over_capacity']>0
            require(not m['changed'] or (m['owned'] and over),'MOE_UNOWNED_WRITE')
            if over:
                key=str(expert)
                self.eligible[key]=self.eligible.get(key,0)+1
                if m['owned']:
                    self.owned+=1
                    self.zero+=int(not m['changed'])
        self.trace.update(repr((plan.valid,routed,plan.mapping)).encode())
        if step.get('branch')=='all_to_all_v':
            self.permutation_proof(plan,m['changed']>0)
        self.changed+=int(m['changed']>0)
        self.calls+=1

    def snapshot(self):
        return dict(order_sha256=self.trace.hexdigest(),local=self.local,calls=self.calls,
                    changed=self.changed,eligible=dict(self.eligible),owned=self.owned,
                    already_zero=self.zero,first=dict(self.first),
                    **({'non_self_inverse':dict(self.permutation)} if self.permutation else {}),
                    **({'fused_readers':dict(self.fused_readers)} if self.fused_readers else {}),
                    **({'reduction':dict(self.reduction)} if self.reduction else {}))


class Forward(TextOperand):
    def __init__(self,live):
        super().__init__(live)
        self.proof=DispatchProof()
        self.consumed = {}

    def install(self):
        x=self.live
        x._bind(x.module,'forward',self.forward)
        if x.run.is_internal_router:
            for method in ('_apply_router_linear','_compute_router_logits'):
                x._bind(x.run,method,self.gate)
        else:
            x._bind(torch.nn.functional,'linear',self.linear)
        if x.model=='v41' or hasattr(self, 'gather'):
            x._bind(x.expert,'forward_impl',self.routed)
        x._bind(x.router,'_compute_routing',self.route)
        for branch, (comm, token) in x.branches.items():
            if branch in ('mc2','all_to_all_v','fused_mc2'):
                x._bind(comm,'prepare',self.partition)
            if branch == 'fused_mc2':
                x._bind(comm,'fused_experts',self._only(branch,self.fused))
                x._bind(comm,'_apply_cann_mega_moe',self._only(branch,self.mega))
            else:
                x._bind(token,'token_dispatch', self._only(branch, self.dispatch))
                x._bind(token,'token_combine', self._only(branch, self.combine))
            x._bind(comm,'finalize', self._only(branch, self.finalize))
        x._bind(x.ops,'npu_moe_token_unpermute',self.unpermute)
        if 'mc2' in x.branches:
            x._bind(x.ops, 'npu_moe_distribute_combine_v2', self.mc2)

    def _only(self, branch, handler):
        def selected(base, *args, **kwargs):
            step = self.current()
            if step is not None and step.get('branch') != branch:
                self.fail(ValueError('MOE_DISPATCH_REBOUND'))
            return handler(base, *args, **kwargs)
        return selected

    def fail(self,exc):
        x=self.live
        if x.pending is not None:
            reason=str(exc)[:144] if str(exc).startswith(('MOE_','D032_','FUSED_','MC2_')) else type(exc).__name__
            x.first_failure=x.first_failure or reason
            x.stats.record('FAILED',error=reason)
            x.pending=None

    def current(self):
        return self.live.pending if self.in_step() else None

    def forward(self,base,*args,**kw):
        if not self.in_step():
            return base(*args,**kw)
        x=self.live
        if x.pending is not None:
            self.fail(ValueError('MOE_REENTRY'))
            return base(*args,**kw)
        x.pending={}
        try:
            result=base(*args,**kw)
            step=x.pending
            if step is not None:
                try:
                    require(step.get('done') and x.bound(),'MOE_INCOMPLETE_FORWARD')
                    info,m=step['frame'],step['metrics']
                    require(result.shape==(step.get('local_rows',step['rows']),x.width),'MOE_OUTPUT_SHAPE')
                    if info[-1]:
                        require(not (m.keys() & step['hashes'].keys()),'MOE_DUPLICATE_METRIC')
                        m.update(reader=x.spec.role.reader(x.model),producer=step['producer'],
                                 dispatch=step.get('branch', type(x.dispatcher).__name__),**step['hashes'])
                    branch = step.get('branch', 'all_gather')
                    proof = self.consumed.setdefault(branch, DispatchProof())
                    proof.record(step, self.mode=='expert_overflow')
                    if branch == 'all_gather':
                        self.proof = proof
                    self.record_read(info,len(result),result,m,step.get('source'))
                    if info[-1] and info[2] not in proof.first:
                        # Unlike the normal sample, retain the first completed selector
                        # even on a non-owning rank or a within-capacity step.
                        proof.first[info[2]]=dict(
                            step=x.steps,valid=info[1],membership=x.trace.hexdigest(),
                            **{key:m[key] for key in ('before_scores','selector_input','logical',
                                'logical_sets','dispatch_ids','first_ids','first_physical')})
                except Exception as exc:
                    self.fail(exc)
            return result
        finally:
            x.pending=None

    def produced(self,output,method,inputs):
        step=self.current()
        if step is not None:
            try:
                require('score' not in step and output.ndim==2 and output.dtype==torch.float32 and
                        output.shape[1]==self.live.experts,'MOE_GATE')
                step.update(score=output,producer=method)
                if self.mode=='reverse_bf16':
                    step['gate_input']=inputs
            except Exception as exc:
                self.fail(exc)

    def gate(self,base,*args,**kw):
        result=base(*args,**kw)
        self.produced(result,base.__name__,args[0] if args else kw.get('router_input',kw.get('hidden_states')))
        return result

    def linear(self,base,*args,**kw):
        result=base(*args,**kw)
        if self.current() is not None and same(args[1] if len(args)>1 else kw.get('weight'),self.live.gate):
            self.produced(result,'gate.weight:F.linear',args[0] if args else kw['input'])
        return result

    def partition(self,base,*args,**kw):
        # Prepare and finalize are native. Observe their actual shard, including
        # uneven splits, without replaying or synthesizing a collective.
        out=base(*args,**kw)
        step=self.current()
        if step is None:
            return out
        x=self.live
        if x.frame is None:
            x.pending=None  # Dummy runner still executes the native dispatcher.
            return out
        try:
            import inspect
            from .bindings.combine import selector_partition
            call=inspect.signature(base).bind(*args,**kw)
            call.apply_defaults()
            raw=call.arguments['router_logits']
            require(same(raw,step['score']) and 'local_rows' not in step,'MOE_SELECTOR_SOURCE')
            pf=base.__self__.prepare_finalize
            spans,offset=selector_partition(x.frame,raw,out,pf.tp_size,pf.tp_rank,
                                      already_parallel=call.arguments['replace_allreduce'])
            if not spans:
                x.pending=None
                return out
            step.update(local_rows=len(raw),score=out.router_logits,source_spans=spans)
            if 'gate_input' in step:
                value=step['gate_input']
                require(len(value)==len(raw),'MOE_GATE_INPUT')
                local=value.new_zeros((len(out.router_logits),value.shape[1]))
                for r in spans:
                    local[r.start:r.stop].copy_(value[offset+r.start:offset+r.stop])
                step['gate_input']=local
        except Exception as exc:
            self.fail(exc)
        return out

    def routed(self,base,*args,**kw):
        # The dispatcher is shared across layers. Only the actual routed experts
        # object is allowed to consume the selection for this invocation.
        step=self.current()
        if step is not None:
            try:
                require('expert' not in step and self.live.bound(),'MOE_REPLAY_BINDING')
                step['expert']=self.live.expert
            except Exception as exc:
                self.fail(exc)
        return base(*args,**kw)

    def route(self,base,*args,**kw):
        step=self.current()
        if step is None:
            return base(*args,**kw)
        x=self.live
        try:
            require(x.model!='v41' or step.get('expert') is x.expert,'MOE_SELECTOR_OWNER')
            ctx=sys.modules[PREFIX+'moe_comm_method']._EXTRA_CTX
            path=type(ctx.moe_comm_method).__name__
            x.paths[path]=x.paths.get(path,0)+1
            from .bindings.combine import select
            branches = getattr(x, 'branches', None)
            step['branch'] = select(branches, ctx.moe_comm_method) if branches else 'all_gather'
            require((branches or ctx.moe_comm_method is x.comm) and not ctx.in_profile_run and x.bound(),
                    'MOE_UNSUPPORTED_DISPATCH:'+path)
            pool=getattr(getattr(x.router,'_expert_pool_binding',None),'dspark_expert_pool',None)
            require(not (pool is not None and pool.active) and
                    (step['branch'] == 'fused_mc2' or
                     (x.router.eplb_state is None and not getattr(x.expert,'dynamic_eplb',False)
                      and not getattr(x.router,'_use_gating_top_k_with_map',False))),
                    'MOE_REMAPPED_LOGICAL_IDS')
            require(len(args)>=2 and 'router_logits' not in kw and 'score' in step and
                    'frame' not in step and same(args[1],step['score']),'MOE_UNPROVEN_SCORES')
            scores=args[1]
            info=(self.frame_info(step['source_spans']) if step['branch']!='all_gather'
                  and 'source_spans' in step else self.frame(len(scores)))
            replacement=scores
            metrics={}
            if self.mode=='router_round':
                replacement,metrics=quantize_scores(scores,info[0],x.spec)
            elif self.mode=='reverse_bf16':
                from .bindings.router import reverse
                k=x.runner.vllm_config.model_config.hf_text_config.num_experts_per_tok
                replacement,metrics=reverse(step.pop('gate_input'),x.gate,scores,info[0],x.spec.gain,k)
            step.update(frame=info,rows=len(scores),metrics=metrics,hashes={})
            if info[-1]:
                step['hashes'].update(before_scores=_hash(scores),selector_input=_hash(replacement))
                if self.mode in ('router_round','reverse_bf16'):
                    step['source']=step['hashes']['before_scores']
            args=(args[0],replacement,*args[2:])
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        result=base(*args,**kw)
        try:
            weights,logical=result
            require(logical.shape==weights.shape and len(logical)==len(scores),'MOE_SELECTION')
            # Most selectors return logical IDs. Ascend's gated EPLB kernel
            # may already return physical IDs, including on its first call.
            step.update(logical=logical.clone(),selected_weights=weights.clone())
        except Exception as exc:
            self.fail(exc)
        return result

    def fused(self,base,*args,**kw):
        step=self.current()
        if step is None:
            return base(*args,**kw)
        try:
            from .bindings.combine import fused_plan
            x=self.live
            req=args[0] if args else kw['fused_experts_input']
            require(self.mode in ('router_round','reverse_bf16') and 'plan' not in step
                    and (x.model!='v41' or step.get('expert') is x.expert)
                    and getattr(req,'layer',x.expert) is x.expert
                    and not x.shared, 'MOE_FUSED_OWNER')
            table = x.log2phy
            count = x.experts
            state = x.router.eplb_state
            if state is not None:
                require(table is None and isinstance(state.expert_replica_routing_table, torch.Tensor)
                        and state.expert_replica_routing_table.ndim == 2, 'MOE_LOG2PHY')
                table = state.expert_replica_routing_table
                count = x.expert.moe_config.num_experts
            plan=fused_plan(step['logical'],step['selected_weights'],req,step['frame'][0],x.experts,
                            table, mapped=bool(getattr(x.router,'_use_gating_top_k_with_map',False)),
                            physical_count=count)
            step.update(plan=plan,fused_input=req,physical=req.topk_ids.clone())
            if step['frame'][-1]:
                ids=step['logical'].new_tensor([plan.logical[i] for i in plan.valid])
                step['hashes'].update(logical=_hash(ids),logical_sets=_hash(ids.sort(dim=1).values),
                    dispatch_ids=_hash(req.topk_ids),selected_weights=_hash(req.topk_weights),
                    first_ids=ids[0].tolist(),first_physical=req.topk_ids[plan.valid[0]].tolist())
            use_mega=sys.modules[PREFIX+'moe_comm_method']._EXTRA_CTX.use_mega_moe
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        result=base(*args,**kw)
        if self.current() is not None:
            try:
                require(step.get('mega',False) is bool(use_mega) and result.routed_out.ndim==2
                        and len(result.routed_out)==step['rows'], 'MOE_FUSED_CONSUMPTION')
                step['combined']=result.routed_out
                step['metrics']['fused_reader']='cann_mega_moe' if use_mega else 'dispatch_ffn_combine'
            except Exception as exc:
                self.fail(exc)
        return result

    def mega(self,base,*args,**kw):
        step=self.current()
        if step is not None:
            try:
                req=args[0] if args else kw['fused_experts_input']
                require(req is step['fused_input'] and 'mega' not in step
                        and torch.equal(req.topk_ids,step['physical'])
                        and match_weights(req.topk_weights,step['selected_weights'],step['plan'].valid), 'MOE_MEGA_SOURCE')
                step['mega']=True
            except Exception as exc:
                self.fail(exc)
        return base(*args,**kw)

    def dispatch(self,base,*args,**kw):
        step=self.current()
        if step is None:
            return base(*args,**kw)
        result=base(*args,**kw)
        x=self.live
        try:
            require(x.model!='v41' or step.get('expert') is x.expert,'MOE_FOREIGN_EXPERT')
            p=kw['token_dispatch_input']
            r=p.routing
            require(not args and 'logical' in step and 'plan' not in step and
                    r.expert_map is x.mapped and not r.apply_router_weight_on_input and
                    not r.global_redundant_expert_num and (step.get('branch') == 'mc2' or result.group_list_type==1),
                    'MOE_DISPATCH_PROTOCOL')
            if step.get('branch', 'all_gather') != 'all_gather':
                from .bindings.combine import source_plan
                require(not x.shared and x.log2phy is None, 'MOE_REMAPPED_LOGICAL_IDS')
                plan = source_plan(step['branch'], step['logical'], p, result.combine_metadata,
                                   step['frame'][0], x.experts, step['selected_weights'])
                step.update(plan=plan, md=result.combine_metadata)
                if step['frame'][-1]:
                    valid = list(plan.valid)
                    ids = step['logical'][valid]
                    step['hashes'].update(logical=_hash(ids), logical_sets=_hash(ids.sort(dim=1).values),
                        first_ids=ids[0].tolist(), dispatch_ids=_hash(p.topk_ids),
                        first_physical=p.topk_ids[valid[0]].tolist())
                return result
            if r.expert_map is None:
                size,idx=1,0
            else:
                ep=sys.modules[PREFIX+'token_dispatcher'].get_ep_group()
                size,idx=ep.world_size,ep.rank_in_group
            start,end=owning_range(x.module,x.dispatcher,size,idx)
            md=result.combine_metadata
            require(result.group_list.numel()==end-start,'MOE_COUNT_GEOMETRY')
            plan=checked_dispatch(step['logical'],p.topk_ids,md.expanded_row_idx,
                    result.group_list,step['frame'][0],experts=x.experts,local_start=start,
                    shared=x.shared,log2phy=x.log2phy)
            k=step['logical'].shape[1]
            w=p.topk_weights
            require(w.shape==p.topk_ids.shape and match_weights(w[:,:k],step['selected_weights'],plan.valid)
                    and (not x.shared or bool((selected_rows(w,plan.valid)[:,k:]==1).all().item())),'MOE_SELECTION_WEIGHTS')
            actual=w if r.expert_map is None else w*(r.expert_map[p.topk_ids]!=-1)
            require(match_weights(md.topk_weights,actual,plan.valid),'MOE_EP_WEIGHTS')
            step.update(plan=plan,md=md)
            if step['frame'][-1]:
                valid=torch.tensor(plan.valid,device=w.device,dtype=torch.int64)
                ids=step['logical'].index_select(0,valid)
                step['hashes'].update(logical=_hash(ids),logical_sets=_hash(ids.sort(dim=1).values),
                    first_ids=ids[0].tolist(),physical_sha256=_hash(p.topk_ids),permutation=_hash(md.expanded_row_idx),
                    dispatch_ids=_hash(p.topk_ids[:,:k]),selected_weights=_hash(w),
                    group_list=_hash(result.group_list),local=[start,end],shared=x.shared,
                    sorted_input=_hash(result.hidden_states),first_physical=p.topk_ids[plan.valid[0]].tolist())
        except Exception as exc:
            self.fail(exc)
        return result

    def combine(self,base,*args,**kw):
        step=self.current()
        if step is None:
            return base(*args,**kw)
        try:
            hidden=kw['hidden_states']
            require('plan' in step and 'expert_result' not in step and
                    step['md'] is kw['combine_metadata'] and hidden.ndim==2 and
                    (step.get('branch','all_gather') != 'all_gather' or
                     len(hidden)>=len(step['plan'].local_order)),'MOE_MLP_RESULT')
            step['expert_result']=hidden
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        result=base(*args,**kw)
        if self.current() is not None:
            try:
                require(step.get('unpermuted') is not None and
                        same(result,step['unpermuted']),'MOE_COMBINE_READ')
                step['combined']=result
            except Exception as exc:
                self.fail(exc)
        return result

    def weighted(self, base, step, args, kw):
        from .bindings.combine import private_combine
        try:
            require(not args, 'MOE_READER_POSITIONAL')
            key = 'expert_scales' if step['branch'] == 'mc2' else 'probs'
            private = private_combine(step['branch'], step, kw, self.live.spec)
            if step['frame'][-1]:
                step['hashes'].update(before_weights=_hash(kw[key]), probs=_hash(private[key]))
                if self.mode == 'expert_overflow':
                    step['source'] = step['hashes']['before_weights']
        except Exception as exc:
            self.fail(exc)
            return base(*args, **kw)
        out = base(**private)
        step['unpermuted'] = out
        return out

    def mc2(self, base, *args, **kw):
        step = self.current()
        if step is None or step.get('branch') != 'mc2' or 'expert_result' not in step:
            return base(*args, **kw)
        return self.weighted(base, step, args, kw)

    def unpermute(self,base,*args,**kw):
        step=self.current()
        if step is None or 'expert_result' not in step or 'unpermuted' in step:
            return base(*args,**kw)
        if step.get('branch') == 'mc2':
            return base(*args, **kw)
        if step.get('branch') == 'all_to_all_v':
            if kw.get('probs') is None:
                return base(*args, **kw)
            return self.weighted(base, step, args, kw)
        try:
            md,hidden=step['md'],step['expert_result']
            original=kw['probs']
            require(not args and same(kw['permuted_tokens'],hidden) and
                    torch.equal(kw['sorted_indices'],torch.abs(md.expanded_row_idx)) and
                    match_weights(original,md.topk_weights.to(hidden.dtype),step['plan'].valid), 'MOE_UNPERMUTE_ARGUMENTS')
            operand=original
            if self.mode=='expert_overflow':
                operand,step['metrics']=active_overflow(step['plan'],original,self.live.spec)
            if step['frame'][-1]:
                step['hashes'].update(expert_result=_hash(hidden),abs_indices=_hash(kw['sorted_indices']),
                                      before_weights=_hash(original),probs=_hash(operand))
                if self.mode=='expert_overflow':
                    step['source']=step['hashes']['before_weights']
            kw['probs']=operand
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        out=base(*args,**kw)
        step['unpermuted']=out
        return out

    def finalize(self,base,*args,**kw):
        step=self.current()
        if step is None:
            return base(*args,**kw)
        try:
            require('combined' in step and same(kw['hidden_states'],step['combined'])
                    and 'done' not in step,'MOE_FINALIZE_SOURCE')
            if step['frame'][-1]:
                step['hashes'].update(combined=_hash(kw['hidden_states']))
        except Exception as exc:
            self.fail(exc)
            return base(*args,**kw)
        out=base(*args,**kw)
        try:
            require(len(out)==step.get('local_rows',step['rows']),'MOE_FINALIZED_ROWS')
            if step['frame'][-1]:
                step['hashes'].update(finalized=_hash(out))
            step['done']=True
        except Exception as exc:
            self.fail(exc)
        return out
