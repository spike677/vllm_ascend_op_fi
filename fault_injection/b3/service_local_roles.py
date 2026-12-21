"""Qwen4 local readers under paired control. EP may execute a different set of rows.

Bind once per Worker boot. Only admission uses the world group. Each reader
has its own group and the extent of a shared expert is its physical TP group.
"""
from hashlib import sha256
import sys

import torch

from . import service_gate as gate, service_mlp as mlp, service_sampling_site as sampler
from .environment import fingerprint
from .quant import same
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import CONTRACTS, GATE_NAME, MLP_NAME, SAMPLING_NAME
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .service_sampling import Q4Sampling

NAMES=(GATE_NAME,MLP_NAME,SAMPLING_NAME)
MAX_STEPS=96
MAX_EDGES=512


def _proof(x,record):
    fields={k:v for k,v in record.items() if k not in ('witness','candidate_only','reason','permit','upstream')}
    return location_identity(x,record['site'],record['method'],record['ownership'],
                             dict(binding=fields,group=x['replica']))


def _layout(t):
    return (id(t),t.data_ptr(),t.dtype,t.device,tuple(t.shape),t.stride())


def _pins(r,name,obj):
    main=(r.execute_model,r.prepare_inputs)
    if name==GATE_NAME:
        site,_,shared,c,experts,_=gate.select_gate(r,True)
        group=c.moe_config.tp_group
        require(shared is obj and not c.moe_config.is_sequence_parallel and
                c._select_mlp_path().name==gate.LINEAR and c.parallel_mode().name in gate.LAYOUTS and
                all(p.weight.dtype==torch.bfloat16 for p in (shared.gate_up_proj,shared.down_proj)),
                'LOCAL_GATE_PATH')
        return main+(site,c,experts,id(group),tuple(group.ranks),group.rank_in_group,
                c.parallel_mode().name,c._finish_shared_mlp,c._finish_linear_wrapped_mlp,c.part2,
                c._prepare_linear_input_for_overlap,c._finalize_local_dp_output,
                shared.act_fn.forward_oot,shared.down_proj.forward,sys.modules['torch_npu'].npu_swiglu,
                tuple((k,_layout(t)) for k,t in gate.witnesses(shared).items()))
    if name==MLP_NAME:
        site,block,reader=mlp.owners(r,'q4')
        require(block.mlp is obj and mlp.unsharded(block,True),'LOCAL_MLP_PATH')
        return main+(site,block.forward,obj.forward,reader.combine,reader.combine_and_mix,
                     _layout(obj.gate.weight))
    require(name==SAMPLING_NAME and r.sampler is obj and obj.trace_replay_state is None
            and not obj.use_flashinfer and not obj.use_xpu_sampler,'LOCAL_SAMPLING_PATH')
    api=sys.modules['vllm.v1.worker.gpu.sample.sampler']
    return main+(r.sample,obj.sample,obj._sample_random,api.gumbel_sample,api.gumbel_sample._impl)


def _verify_tp(rows,team,name):
    spec=CONTRACTS[name]
    one=rows[0]
    d=one['dispatch']
    if name==SAMPLING_NAME:
        sampler.validate_group(rows,team,spec)
    elif name==GATE_NAME:
        layout=d['layout']
        require(d['path']==gate.LINEAR and layout in gate.LAYOUTS and
                (layout!='SHARED_EXPERT_DATA_PARALLEL_ONLY' or len(team)>1) and
                d['gate_up_width']>0 and d['gate_up_width']%2==0,'LOCAL_GATE_LAYOUT')
        for i,row in enumerate(rows):
            require(row['ownership']==dict(layout=layout,member=i,members=list(team),paired_width=d['gate_up_width'])
                    and row['replica']==row['operands'] and gate.gate_replica(layout,row['replica'])==
                    gate.gate_replica(layout,one['replica']),'LOCAL_GATE_MEMBER')
    else:
        require(name==MLP_NAME and not d['sequence_parallel'] and
                all(row['replica']==one['replica'] and row['ownership']==one['ownership'] for row in rows)
                and one['ownership']['layout']=='replicated_hidden','LOCAL_MLP_GROUP')


def verify_sites(rows,owners,identities,name):
    owners.verify_identities(identities)
    require(name in NAMES and len(owners.tp)==2 and len(owners.tp[0]) in (1,2)
            and len(rows)==len(owners.members),'LOCAL_MEMBERS')
    spec=CONTRACTS[name]
    adapter=_variants()[name][1]
    first=rows[0]
    require(first['dispatch']['consumer']==spec.role.reader('q4'),'LOCAL_READER')
    for i,(row,x) in enumerate(zip(rows,identities,strict=True)):
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and row['rank']==owners.members[i] and row['boot']==owners.boots[i]
                and row['site']==first['site'] and row['binding_method']==adapter.__name__
                and row['method']==_variants()[name][2].__name__
                and row['role']==spec.role.key and row['dispatch']==first['dispatch']
                and row['semantic']==dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode)
                and row['witness']==_proof(x,row),'LOCAL_MEMBER')
    by_rank={row['rank']:row for row in rows}
    for team in owners.tp:
        _verify_tp([by_rank[rank] for rank in team],team,name)
    # A TP column is replicated across DP. Different TP columns need not be equal.
    for left,right in zip(*owners.tp,strict=True):
        require(by_rank[left]['replica']==by_rank[right]['replica'],'LOCAL_DP_COPY')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[r['witness'] for r in rows]))


class Inventory:
    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and runner.batch_sharder is None
                and deployment(runner)==identity['runtime'],'LOCAL_RUNNER')
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.records={}
        self.errors={}
        for name,(select,adapter,original) in _variants().items():
            try:
                facts,target,cls=select(runner,identity)
                require(cls is original,'LOCAL_BINDING')
                spec=CONTRACTS[name]
                if name==SAMPLING_NAME:
                    self.categorical=sampler.inspect_reader(runner,'q4')
                info=dict(facts,binding_method=adapter.__name__,rank=identity['rank'],boot=identity['boot'],
                          semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
                if name==GATE_NAME:
                    info['replica']=info['operands']
                info['witness']=_proof(identity,info)
                self.records[name]=(info,target,adapter,_pins(runner,name,target))
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
                self.errors[name]=str(exc)[:150] or type(exc).__name__

    def target(self,name):
        require(name in self.records,self.errors.get(name,'LOCAL_SITE'))
        record,obj,adapter,pins=self.records[name]
        r=self.runner
        require(self.boot==fingerprint(self.identity) and r.batch_sharder is None and
                deployment(r)==self.identity['runtime'] and pins==_pins(r,name,obj)
                and (name==SAMPLING_NAME or r.model.get_submodule(record['site']) is obj),'LOCAL_CHANGED')
        return record,obj,adapter

    def discovery(self,names):
        result={}
        for name in names:
            try:
                record,_,_=self.target(name)
                result[name]=dict(record,upstream=self.runner_evidence,candidate_only=True,reason='DP2_READ_ONLY')
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError) as exc:
                result[name]=dict(candidate_only=False,reason=str(exc)[:170])
        return result

    def resolve(self,name,boots):
        rec,module,adapter=self.target(name)
        x=self.identity
        token=permit(name,rec['witness'],x['rank'],local_group(x),boots)
        return dict(rec,upstream=self.runner_evidence,permit=token),module,adapter


def _variants():
    return {GATE_NAME:(gate.gate_candidate,ReplicaGate,gate.Q4Gate),
            MLP_NAME:(mlp.mlp_candidate,ReplicaMLP,mlp.Q4MLP),
            SAMPLING_NAME:(sampler.candidate,ReplicaSampling,Q4Sampling)}

def _key(sequence):
    require(type(sequence) is str and sequence,'LOCAL_SEQUENCE')
    return sha256(sequence.encode()).hexdigest()


class _Trace:
    inventory_type=Inventory
    axis=None

    @property
    def inside(self):
        return self.axis is not None or self.thread is not None

    def _start(self,runner,module,inventory,name,measure):
        require(type(inventory) is self.inventory_type and inventory.runner is runner and not measure
                and inventory.target(name)[1] is module,'LOCAL_TARGET')
        self.inventory=inventory
        self.entries=[]
        self.omitted=self.samples=self.empty=self.dummy=0

    def _save(self,step):
        n=len(step['requests'])
        if self.samples+n<=MAX_EDGES and len(self.entries)<MAX_STEPS:
            self.entries.append(step)
            self.samples+=n
        else:
            self.omitted+=1

    def report(self):
        return dict(super().report(),replica_axis=dict(engine=self.inventory.identity['replica']['engine'],
                    dummy=self.dummy,no_forward=self.empty,omitted=self.omitted,steps=list(self.entries)))


class _Scheduled(_Trace):
    def execute(self,base,scheduler_output,*args,**kwargs):
        require(not self.inside and self.frame is self.pending is None,'LOCAL_REENTRY')
        call=self.inventory.signature.bind(scheduler_output,*args,**kwargs)
        call.apply_defaults()
        dummy=call.arguments['dummy_run']
        require(type(dummy) is bool and call.arguments['is_profile'] is False,'LOCAL_PROFILE')
        if dummy or scheduler_output.total_num_scheduled_tokens==0:
            if dummy:
                self.dummy+=1
            else:
                require(not scheduler_output.num_scheduled_tokens,'LOCAL_EMPTY')
                self.empty+=1
            return base(scheduler_output,*args,**kwargs)
        try:
            out=super().execute(base,scheduler_output,*args,**kwargs)
            if self.axis is None or 'receipt' not in self.axis:
                self.first_failure=self.first_failure or 'LOCAL_READER_MISSING'
            else:
                self._save(self.axis)
            return out
        finally:
            self.axis=None
            self.finalize=None

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is not None:
            n=scheduler_output.total_num_scheduled_tokens
            spans=local_spans(*self.frame,n)
            slots=[self.frame[0]['request_to_state_slot'][s.sequence] for s in spans]
            require(sum(s.stop-s.start for s in spans)==n and len(set(slots))==len(spans)
                    and all(type(i) is int and 0<=i<self.inventory.identity['runtime']['capacity'] for i in slots),
                    'LOCAL_SCHEDULE')
            self.axis=dict(requests=[_key(s.sequence) for s in spans],slots=slots,
                           counts=[s.stop-s.start for s in spans])
        return batch


class _GateRead(gate.GateCall):
    def finish_shared(self,base,submitted_gate_up,milestones):
        live=self.live
        if self.in_step() and (live.finalize is not None or 'receipt' in live.axis):
            live.first_failure=live.first_failure or 'GATE_DUPLICATE'
            return base(submitted_gate_up,milestones)
        return super().finish_shared(base,submitted_gate_up,milestones)

    def activation(self,base,*args,**kw):
        result=super().activation(base,*args,**kw)
        step=self.current()
        if step is not None and step.get('reader'):
            step['act_result']=result
        return result

    def down(self,base,*args,**kwargs):
        step=self.current()
        out=base(*args,**kwargs)
        if step is not None:
            try:
                require('act_result' in step and not step.get('down') and len(args)==1 and not kwargs
                        and same(args[0],step['act_result']) and out[0].shape==step['submitted'].hidden_states.shape,
                        'GATE_DOWN_OPERAND')
                step['down']=True
            except Exception as e:
                self.refuse(e)
        return out

    def record_step(self,step,output):
        live=self.live
        require(step.get('down') and live.axis is not None,'GATE_DOWN_MISSING')
        m=step['metrics']
        record=dict(physical=len(output),total=step['size'],offset=step['start'],valid=m['valid_rows'],
                    changed=m['changed_rows'],pieces=len(step['local']),width=m['width'],
                    reader='npu_swiglu',down=True,returned=False)
        super().record_step(step,output)
        if live.layout=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
            live.finalize=(output,step['submitted'].local_dp_metadata,record)
        else:
            live.axis['receipt']=record

    def gathered(self,base,shared_out,metadata):
        live=self.live
        pending=live.finalize if self.in_step() else None
        out=base(shared_out,metadata)
        if pending is not None:
            original,expected,record=pending
            live.finalize=None
            start,n=record['offset'],record['valid']
            if (same(original,shared_out) and metadata==expected and
                    out.shape==(record['total'],live.hidden) and out.dtype==shared_out.dtype
                    and torch.equal(out[start:start+n],shared_out[:n])):
                live.axis['receipt']=dict(record,returned=True)
            else:
                live.first_failure=live.first_failure or 'GATE_RETURN_SLICE'
        return out


class ReplicaGate(_Scheduled,gate.Q4Gate):
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,GATE_NAME,measure)
        super().__init__(runner,module,sys.modules['torch_npu'],spec)
        self.finalize=None
        self.path=_GateRead(self)

    def attach(self):
        super().attach()
        try:
            self._bind(self.module.down_proj,'forward',self.path.down)
            if self.layout=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
                self._bind(self.controller,'_finalize_local_dp_output',self.path.gathered)
        except Exception:
            self.detach()
            raise


class _Residual(mlp.MLPOperand):
    def record_read(self,info,n,out,metrics,source):
        require(self.live.axis is not None and 'receipt' not in self.live.axis,'MLP_DUPLICATE')
        positions=self.read_positions.reshape(-1,n)[0]
        starts=positions[[s.start for s in info[0]]].tolist()
        super().record_read(info,n,out,metrics,source)
        self.live.axis['receipt']=dict(physical=n,valid=metrics['valid_rows'],first=starts,
               selected=metrics['selected_rows'],changed=metrics['changed_rows'],reader=self.branch)

    def reader(self,base,*args,**kwargs):
        if not self.in_step() or self.live.pending is None:
            return base(*args,**kwargs)
        self.branch=base.__name__
        self.read_positions=self.live.pending[1]
        try:
            return super().reader(base,*args,**kwargs)
        finally:
            self.read_positions=None


class ReplicaMLP(_Scheduled,mlp.Q4MLP):
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,MLP_NAME,measure)
        super().__init__(runner,module,inventory,spec)
        self.path=_Residual(self)

class ReplicaSampling(_Trace,Q4Sampling):
    """Observe the very operand passed into the registered categorical reader."""

    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,SAMPLING_NAME,measure)
        super().__init__(runner,module,inventory,spec)

    def _reader_binding(self,runner,measure):
        return self.inventory.categorical

    def consume(self,base,*args,**kwargs):
        def observed(logits,mapping,temps,seeds,positions,**opts):
            result=base(logits,mapping,temps,seeds,positions,**opts)
            ctx=self.frame
            ix=mapping.tolist()
            seed=seeds[ix].tolist()
            require(self.axis is None and result.ndim==1 and len(ix)==len(seed)==len(result),'LOCAL_CDF_SHAPE')
            self.axis=dict(slots=ix,positions=ctx.before.tolist(),used=positions.tolist(),
                selected=list(ctx.selected),seeds=[_key(str(z)) if i in ctx.selected else None
                                                  for i,z in enumerate(seed)])
            return result
        return super().consume(observed,*args,**kwargs)

    def invoke(self,base,hidden_states,input_batch,*args,**kwargs):
        require(self.axis is None,'LOCAL_CDF_REENTRY')
        try:
            out,ids,valid,facts=super().invoke(base,hidden_states,input_batch,*args,**kwargs)
            # CategoricalRead already required the real sampled ids and counts
            # to match. Do not expose tokens belonging to unfinished prefill.
            require(self.axis is not None and facts['restored'] and self.axis['selected']==facts['valid']
                    and len(set(ids))==len(ids),'LOCAL_CDF_IDS')
            values=out[0].sampled_token_ids.view(-1).tolist()
            chosen=[v if i in valid else None for i,v in enumerate(values)]
            self._save(dict(self.axis,requests=[_key(s) for s in ids],valid=list(valid),tokens=chosen,
                            random=facts['random'],counts=[int(v) for v in input_batch.num_scheduled_tokens]))
            return out,ids,valid,facts
        finally:
            self.axis=None
