"""Qwen4 local readers under paired control. EP may execute a different set of rows.

Bind once per Worker boot. Only admission uses the world group. Each reader
has its own group and the extent of a shared expert is its physical TP group.
"""
from hashlib import sha256
from collections import Counter
import threading
from . import service_layer_roles as roles
import sys

import torch

from . import service_gate as gate, service_mlp as mlp, service_sampling_site as sampler
from .environment import fingerprint
from .quant import same
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require, SqueezeV2
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import CONTRACTS, GATE_NAME, MLP_NAME, SAMPLING_NAME
from .service_profiles import Q4
from .bindings.adapters import family_for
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


def _shared_owner(run,shared):
    # vLLM registers the same shared MLP under MoERunner.SharedExperts as well.
    holder=getattr(run,'_shared_experts',None)
    if holder is None:
        return None
    require(holder._layer is shared and run.get_submodule('_shared_experts._layer') is shared,
            'LOCAL_SHARED_OWNER')
    return holder


def _pins(r,name,obj,index=None):
    if isinstance(obj,tuple):
        return tuple(_pins(r,name,m,i) for i,m in enumerate(obj))
    main=(r.execute_model,r.prepare_inputs)
    if name==GATE_NAME:
        site,_,shared,c,experts,_=gate.select_gate(r,True,index=index)
        group=c.moe_config.tp_group
        require(shared is obj and not c.moe_config.is_sequence_parallel and
                c._select_mlp_path().name==gate.LINEAR and c.parallel_mode().name in gate.LAYOUTS and
                all(p.weight.dtype==torch.bfloat16 for p in (shared.gate_up_proj,shared.down_proj)),
                'LOCAL_GATE_PATH')
        return main+(site,c,experts,_shared_owner(experts,shared),id(group),tuple(group.ranks),group.rank_in_group,
                group.all_gather if c.parallel_mode().name==gate.LAYOUTS[1] else None,
                c.parallel_mode().name,c._finish_shared_mlp,c._finish_linear_wrapped_mlp,c.part2,
                c._prepare_linear_input_for_overlap,c._finalize_local_dp_output,
                shared.act_fn.forward_oot,shared.down_proj.forward,sys.modules['torch_npu'].npu_swiglu,
                tuple((k,_layout(t)) for k,t in gate.witnesses(shared).items()))
    if name==MLP_NAME:
        site,block,reader=mlp.owners(r,family_for(Q4),index=index)
        require(block.mlp is obj and mlp.unsharded(block,True),'LOCAL_MLP_PATH')
        return main+(site,block.forward,obj.forward,reader.combine,reader.combine_and_mix,
                     _layout(obj.gate.weight))
    require(name==SAMPLING_NAME and r.sampler is obj and obj.trace_replay_state is None
            and not obj.use_flashinfer and not obj.use_xpu_sampler,'LOCAL_SAMPLING_PATH')
    api=sys.modules['vllm.v1.worker.gpu.sample.sampler']
    return main+(r.sample,obj.sample,obj._sample_random,api.gumbel_sample,getattr(api.gumbel_sample, '_impl', api.gumbel_sample))


def reader_path(index,count):
    cfg=roles.rules()[1][family_for(Q4)]
    rule=cfg['roles'][mlp.MLP.key]
    if index+1==count:
        return cfg['root'].rsplit('.',1)[0]+'.'+rule['terminal']
    return f"{cfg['root']}.{index+1}.{rule['reader']}"


def _site_rows(row,paths,name):
    d=row['dispatch']
    owners=row['ownership']
    copies=row['replica']
    if name==GATE_NAME:
        require(copies==row['operands'],'LOCAL_GATE_MEMBER')
    per_site=len(paths)>1
    records=[]
    for i,(path,point,owner,copy) in enumerate(zip(paths,(d,*d['additional']),
            owners['by_site'] if per_site else [owners],copies['by_site'] if per_site else [copies],strict=True)):
        require(point['layer']==i and point['consumer']==CONTRACTS[name].role.reader(family_for(Q4)),'LOCAL_POINT')
        if name==MLP_NAME:
            require(point['reader_path']==reader_path(i,len(paths)),'LOCAL_READER_PATH')
        records.append(dict(site=path,dispatch=point,ownership=owner,replica=copy,operands=copy))
    return records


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
    require(first['dispatch']['consumer']==spec.role.reader(family_for(Q4)),'LOCAL_READER')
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
    if name!=SAMPLING_NAME and 'paths' in first['dispatch']:
        plan=first['dispatch']
        roles.reviewed(plan,family_for(Q4),identities[0]['runtime']['text_type'])
        paths=roles.paths(family_for(Q4),spec.role,plan['axis'])
        require(paths and list(paths)==plan['paths'] and first['site']==roles.display(family_for(Q4),paths)
                and plan['manifest']==roles.rules()[0],'LOCAL_SCOPE')
        per_rank={r:_site_rows(row,paths,name) for r,row in by_rank.items()}
        for team in owners.tp:
            for layer in zip(*(per_rank[r] for r in team),strict=True):
                _verify_tp(layer,team,name)
    else:
        for team in owners.tp:
            _verify_tp([by_rank[rank] for rank in team],team,name)
    # A TP column is replicated across DP. Different TP columns need not be equal.
    for left,right in zip(*owners.tp,strict=True):
        require(by_rank[left]['replica']==by_rank[right]['replica'],'LOCAL_DP_COPY')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[r['witness'] for r in rows]))


class Inventory:
    layered=(GATE_NAME,MLP_NAME)

    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and runner.batch_sharder is None
                and deployment(runner)==identity['runtime'],'LOCAL_RUNNER')
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.records={}
        self.writers={}
        self.errors={}
        self.provenance={}
        try:
            self.layers,self.kinds=roles.text_axis(runner,family_for(Q4))
            self.review=roles.axis_review(family_for(Q4),identity['runtime']['text_type'],self.kinds)
        except (ValueError,RuntimeError,LookupError,TypeError,AttributeError) as exc:
            self.errors.update({k:str(exc)[:150] for k in (GATE_NAME,MLP_NAME)})
        # Only check alias multiplicity at binding time. Selection uses the installed paths.
        uses={}
        if not self.errors:
            for path,module in runner.model.named_modules(remove_duplicate=False):
                uses.setdefault(id(module),[]).append(path)
        for name,(select,adapter,original) in _variants().items():
            if name in self.errors:
                continue
            try:
                evidence=dict(measured=dict(self.runner_evidence.get('measured',{})),
                              unverified=list(self.runner_evidence.get('unverified',())))
                self.provenance[name]=evidence
                if name==SAMPLING_NAME:
                    facts,target,cls=select(runner,identity)
                    require(cls is original,'LOCAL_BINDING')
                    upstream=facts.pop('upstream')
                    evidence['measured'].update(upstream['measured'])
                    evidence['unverified'].extend(upstream.get('unverified',()))
                    self.categorical=sampler.inspect_reader(runner,family_for(Q4))
                else:
                    facts,target=self._bind_layers(name,select,original,evidence,uses)
                spec=CONTRACTS[name]
                info=dict(facts,binding_method=adapter.__name__,rank=identity['rank'],boot=identity['boot'],
                          semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
                info['witness']=_proof(identity,info)
                pins=_pins(runner,name,target)
                self.writers[name]=tuple(dict.fromkeys(self._writers(name,target)))
                self.records[name]=(info,target,adapter,pins)
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
                self.errors[name]=str(exc)[:150] or type(exc).__name__

    def _writers(self,name,target):
        """Expected hook owners from this inventory, before any wrapper is installed."""
        if name==SAMPLING_NAME:
            root,leaf,_,_=self.categorical
            yield id(root),'sample'
            yield id(leaf),Q4Sampling.leaf_name
            return
        yield id(self.runner),'execute_model'
        yield id(self.runner),'prepare_inputs'
        if name==GATE_NAME:
            yield id(sys.modules['torch_npu']),'npu_swiglu'
        for i,obj in enumerate(target):
            if name==GATE_NAME:
                ctl=self.layers[i].mlp.experts.ascend_shared_experts
                yield id(ctl),'_finish_shared_mlp'
                yield id(obj.down_proj),'forward'
                if ctl.parallel_mode().name==gate.LAYOUTS[1]:
                    yield id(ctl),'_finalize_local_dp_output'
                    yield id(ctl.moe_config.tp_group),'all_gather'
            else:
                require(name==MLP_NAME,'LOCAL_LAYER')
                reader=self.runner.model.get_submodule(reader_path(i,len(target)))
                yield id(self.layers[i]),'forward'
                yield id(obj),'forward'
                for method in ('combine','combine_and_mix'):
                    yield id(reader),method

    def _bind_layers(self,name,select,original,evidence,uses):
        from .service_text import _call
        role=CONTRACTS[name].role
        paths=roles.paths(family_for(Q4),role,self.kinds)
        require(paths and len(paths)==len(self.layers),'LOCAL_NO_LAYERS')
        module=self.runner.model
        facts=[]
        targets=[]
        named={}
        # Targets and direct readers come from the installed paths only.
        # Collect aliases once before authorizing any member of the inventory.
        for i,path in enumerate(paths):
            obj=module.get_submodule(path)
            named.setdefault(id(obj),[]).append(path)
            if name==MLP_NAME:
                read=reader_path(i,len(paths))
                named.setdefault(id(module.get_submodule(read)),[]).append(read)
        require(all(len(names)==1 for names in named.values()),'LOCAL_ALIAS')
        if name==MLP_NAME:
            require(all(uses.get(key)==names for key,names in named.items()),'LOCAL_ALIAS')
        consumers=set()
        for i,path in enumerate(paths):
            kw=dict(index=i,evidence=evidence)
            if name==MLP_NAME:
                kw['named']=named
            one,obj,cls=select(self.runner,self.identity,**kw)
            require(cls is original and one['site']==path and one['dispatch']['layer']==i,'LOCAL_LAYER')
            if name==GATE_NAME:
                run=self.layers[i].mlp.experts
                aliases=[path]
                if _shared_owner(run,obj) is not None:
                    aliases.append(path.rsplit('.',1)[0]+'.experts._shared_experts._layer')
                require(sorted(uses[id(obj)])==sorted(aliases),'LOCAL_ALIAS')
                require(sorted(uses[id(obj.down_proj)])==sorted(p+'.down_proj' for p in aliases),
                        'LOCAL_READER_ALIAS')
                ctl=run.ascend_shared_experts
                _call(ctl._finish_shared_mlp,'submitted_gate_up','milestones')
                if one['dispatch']['layout']==gate.LAYOUTS[1]:
                    _call(ctl._finalize_local_dp_output,'shared_out','metadata')
                one['dispatch']['aliases']=aliases
                for reader in (run.ascend_shared_experts,obj.down_proj):
                    require(id(reader) not in consumers,'LOCAL_READER_ALIAS')
                    consumers.add(id(reader))
                one['replica']=one['operands']
            else:
                reader=module.get_submodule(one['dispatch']['reader_path'])
                _call(reader.combine,'hidden_states','block_output','injection')
                _call(reader.combine_and_mix,'hidden_states','prev_block_output','prev_injection')
            facts.append(one)
            targets.append(obj)
        first=facts[0]
        record={k:v for k,v in first.items() if k!='witness'}
        record.update(site=roles.display(family_for(Q4),paths),
                      dispatch=dict(first['dispatch'],axis=list(self.kinds),paths=list(paths),
                          geometry=self.review,manifest=roles.rules()[0],
                          additional=[p['dispatch'] for p in facts[1:]]))
        if len(paths)>1:
            for field in ('ownership','replica'):
                record[field]=dict(by_site=[p[field] for p in facts])
            if name==GATE_NAME:
                record['operands']=record['replica']
        return record,tuple(targets)

    def owns(self,name,target):
        row,obj,*_=self.records[name]
        cfg=self.runner.vllm_config.model_config.hf_text_config
        return (target is obj and tuple(cfg.layer_types)==self.kinds and cfg.num_hidden_layers==len(self.kinds)
                and self.runner.model.get_submodule(roles.rules()[1][family_for(Q4)]['root']) is self.layers
                and all(self.runner.model.get_submodule(p) is item for p,item in
                        zip(row['dispatch']['paths'],obj,strict=True)))

    def target(self,name):
        require(name in self.records,self.errors.get(name,'LOCAL_SITE'))
        record,obj,adapter,pins=self.records[name]
        r=self.runner
        require(self.boot==fingerprint(self.identity) and r.batch_sharder is None and
                deployment(r)==self.identity['runtime'] and pins==_pins(r,name,obj)
                and (name==SAMPLING_NAME or self.owns(name,obj)),'LOCAL_CHANGED')
        return record,obj,adapter

    def _upstream(self,name):
        return getattr(self,'provenance',{}).get(name,self.runner_evidence)

    def discovery(self,names):
        result={}
        for name in names:
            try:
                record,_,_=self.target(name)
                result[name]=dict(record,upstream=self._upstream(name),candidate_only=True,reason=(
                    'LAYER_AXIS_UNVERIFIED' if name in self.layered and self.review['different'] else 'DP2_READ_ONLY'))
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError) as exc:
                result[name]=dict(candidate_only=False,reason=str(exc)[:170])
        return result

    def resolve(self,name,boots):
        rec,module,adapter=self.target(name)
        if name in self.layered:
            require(not self.review['different'],'LAYER_AXIS_UNVERIFIED')
        x=self.identity
        token=permit(name,rec['witness'],x['rank'],local_group(x),boots)
        return dict(rec,upstream=self._upstream(name),permit=token),module,adapter


def _variants():
    return {GATE_NAME:(gate.gate_candidate,ReplicaGate,gate.Q4Gate),
            MLP_NAME:(mlp.mlp_candidate,ReplicaMLP,mlp.Q4MLP),
            SAMPLING_NAME:(sampler.candidate,ReplicaSampling,Q4Sampling)}

def _key(sequence):
    require(type(sequence) is str and sequence,'LOCAL_SEQUENCE')
    return sha256(sequence.encode()).hexdigest()


class _Trace:
    joins_dummy = True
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
            self.axis=self._spans=None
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
            self._spans=spans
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
            if (live.gather_result is not None and same(out,live.gather_result[:record['total']])
                    and same(original,shared_out) and metadata==expected and
                    out.shape==(record['total'],live.hidden) and out.dtype==shared_out.dtype
                    and torch.equal(out[start:start+n],shared_out[:n])):
                live.axis['receipt']=dict(record,returned=True,gathered=len(live.gather_result))
            else:
                live.first_failure=live.first_failure or 'GATE_RETURN_SLICE'
        return out


class _DecoderSession(_Scheduled,SqueezeV2):
    """One prepared axis and one set of physical callbacks for the declared decoder targets."""
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,self.name,measure)
        self._init_schedule(runner,module,inventory,spec,measure)
        self.current=None
        self._rows=None
        self.paths=inventory.records[self.name][0]['dispatch']['paths']
        self.points=[self._point(i,obj) for i,obj in enumerate(module)]
        require(len(self.paths)==len(self.points)>0,'LOCAL_BIND_COUNT')

    @classmethod
    def operands(cls,targets):
        values=[cls.factory.operands(m) for m in targets]
        return values[0] if len(values)==1 else dict(by_site=values)

    def bound(self):
        return self.inventory.owns(self.name,self.module) and all(point.bound() for point in self.points)

    def prepare(self,base,scheduler_output,*args,**kw):
        batch=super().prepare(base,scheduler_output,*args,**kw)
        if self.frame is not None:
            from .service_q4_row_extent import row_extent
            extent=row_extent(batch,scheduler_output.total_num_scheduled_tokens,len(self.inventory.identity['tp']))
            self.axis['physical']=extent['physical']
            self._rows=(self._spans,extent['physical'])
            self.cursor=0
            self._starts=None
            for point in self.points:
                point.axis={}
                point.path.refused=False
                point.thread,point.frame,point.prepared_rows=self.thread,self.frame,self._rows
                point.steps=self.steps
                point.finalize=None
        return batch

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'LOCAL_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            self._readers()
        except Exception:
            self.detach()
            raise

    def _begin(self,i):
        if self.thread!=threading.get_ident() or self.frame is None or self.first_failure:
            return False
        if self.cursor!=i or self.current is not None:
            self.first_failure='LOCAL_LAYER_ORDER'
            return False
        self.current=self.points[i]
        return True

    def _finish(self,point):
        self.current=None
        self.first_failure=self.first_failure or point.first_failure
        if 'receipt' in point.axis:
            if self.name==MLP_NAME:
                first=point.axis['receipt']['first']
                if self._starts is not None and self._starts!=first:
                    self.first_failure=self.first_failure or 'LOCAL_MLP_AXIS'
                self._starts=first
            self.cursor+=1

    def execute(self,base,scheduler_output,*args,**kw):
        def forward(*a,**k):
            try:
                out=base(*a,**k)
                if self.frame is None:
                    return out
                receipts=[]
                self.stats.counts.clear()
                for point in self.points:
                    self.stats.counts.update(point.stats.counts)
                    self.first_failure=self.first_failure or point.first_failure
                    if 'receipt' in point.axis and point.pending is point.finalize is None:
                        receipts.append(point.axis['receipt'])
                if self.cursor==len(self.points)==len(receipts):
                    self.axis['receipt']=([dict(v,point=i) for i,v in enumerate(receipts)]
                                          if len(receipts)>1 else receipts[0])
                return out
            finally:
                self.current=self._rows=None
                for point in self.points:
                    point.thread=point.pending=point.frame=point.axis=point.finalize=point.prepared_rows=None
        return super().execute(forward,scheduler_output,*args,**kw)

    def report(self):
        out=super().report()
        points=[]
        for path,p in zip(self.paths,self.points,strict=True):
            item=p.report()
            keys=['attempts','readers','padding','membership_sha256','first_failure']
            if self.name==GATE_NAME:
                keys+=['gate','layout','path','tp','member']
            points.append(dict(site=path,**{k:item[k] for k in keys}))
        if len(points)>1:
            out['points']=points
        elif self.name==GATE_NAME:
            out.update({k:points[0][k] for k in ('gate','layout','path','tp','member')})
        return dict(out,role=self.spec.role.key,reader=self.spec.role.reader(family_for(Q4)),
                    readers=sum(p.completed for p in self.points),padding=sum(p.padding for p in self.points),
                    batches=dict(sum((p.batches for p in self.points),Counter())),
                    skipped=dict(sum((p.stats.skipped for p in self.points),Counter())),
                    membership_sha256=fingerprint([p['membership_sha256'] for p in points]))


class ReplicaGate(_DecoderSession):
    factory=gate.Q4Gate
    name=GATE_NAME

    def _point(self,i,obj):
        p=self.factory(self.runner,obj,sys.modules['torch_npu'],self.spec,index=i)
        p.path=_GateRead(p)
        return p

    def _readers(self):
        groups={id(p.group):p.group for p in self.points if p.layout==gate.LAYOUTS[1]}
        for group in groups.values():
            self._bind(group,'all_gather',self._group_read(group))
        self._bind(self.points[0].ops,'npu_swiglu',self._activation)
        for i,p in enumerate(self.points):
            self._bind(p.controller,'_finish_shared_mlp',self._finish_shared(i))
            self._bind(p.module.down_proj,'forward',p.path.down)
            if p.layout=='SHARED_EXPERT_DATA_PARALLEL_ONLY':
                self._bind(p.controller,'_finalize_local_dp_output',self._gather(i))

    def _group_read(self,group):
        def read(base,*args,**kw):
            p=self.current
            if p is None or self.thread!=threading.get_ident() or p.finalize is None:
                return base(*args,**kw)
            output=base(*args,**kw)
            original=p.finalize[0]
            if (p.group is group and p.gather_result is None and len(args)==1 and kw=={'dim':0}
                    and same(args[0],original) and isinstance(output,torch.Tensor)
                    and output.shape==(len(original)*p.tp,p.hidden) and output.dtype==original.dtype):
                p.gather_result=output
            else:
                p.first_failure=p.first_failure or 'GATE_TP_GATHER'
            return output
        return read

    def _activation(self,base,*args,**kw):
        if self.current is None or self.thread!=threading.get_ident():
            return base(*args,**kw)
        return self.current.path.activation(base,*args,**kw)

    def _finish_shared(self,i):
        def call(base,*args,**kw):
            if not self._begin(i):
                return base(*args,**kw)
            p=self.points[i]
            try:
                return p.path.finish_shared(base,*args,**kw)
            finally:
                self._finish(p)
        return call

    def _gather(self,i):
        def call(base,*args,**kw):
            p=self.points[i]
            if p.finalize is None or not self._begin(i):
                return base(*args,**kw)
            p.gather_result=None
            try:
                return p.path.gathered(base,*args,**kw)
            finally:
                p.gather_result=None
                self._finish(p)
        return call


class _Residual(mlp.MLPOperand):
    def frame(self,n):
        spans,physical=self.live.prepared_rows
        require(n==physical,'MLP_RUNNER_EXTENT')
        return self.frame_info(spans)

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


class ReplicaMLP(_DecoderSession):
    factory=mlp.Q4MLP
    name=MLP_NAME

    def _point(self,i,obj):
        p=self.factory(self.runner,obj,self.inventory,self.spec,index=i)
        p.path=_Residual(p)
        return p

    def _readers(self):
        for i,p in enumerate(self.points):
            self._bind(p.layer,'forward',p.path.decoder)
            self._bind(p.module,'forward',self._produce(i))
            for method in ('combine','combine_and_mix'):
                self._bind(p.reader,method,self._read(i))

    def _produce(self,i):
        def call(base,*args,**kw):
            if not self._begin(i):
                return base(*args,**kw)
            try:
                return self.points[i].path.producer(base,*args,**kw)
            finally:
                self.current=None
        return call

    def _read(self,i):
        def call(base,*args,**kw):
            p=self.points[i]
            if p.pending is None or not self._begin(i):
                return base(*args,**kw)
            try:
                if i==len(self.points)-1 and base.__name__!='combine_and_mix':
                    self.first_failure='MLP_TERMINAL_READER'
                    return base(*args,**kw)
                return p.path.reader(base,*args,**kw)
            finally:
                self._finish(p)
        return call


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
