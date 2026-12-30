"""Pinned Qwen4 Q-norm and prepared RoPE paths in the dedicated two-engine service.

One scheduler binding per replica, with owner-specific Q/K readers. Never replace a fused
kernel with a decomposed one or join requests across engines in the forward.
"""
import hashlib
import sys

from . import service_text as text, service_layer_roles as roles
from .environment import fingerprint
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import TEXT_CONTRACTS, ROTARY, NORM
from .service_prepared_text import PreparedText, confirm_objects
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require

NAMES=tuple(TEXT_CONTRACTS)
METHOD='Q4Text.replica.2'
MAX_STEPS=96


def display(paths):
    return roles.display('q4',paths)


def plans(row):
    plan=row['dispatch']
    return (plan,*plan['additional'])


def operands(row):
    return (row['replica'],) if len(plans(row))==1 else row['replica']['by_site']


def _witness(identity,facts):
    return location_identity(identity,facts['site'],METHOD,facts['ownership'],
                             dict(operands=facts['replica'],dispatch=facts['dispatch'],
                                  group=identity['replica']))


def verify_sites(rows,owners,identities,name):
    """Validate both TP partitions independently, then compare equal DP columns."""
    owners.verify_identities(identities)
    width=len(owners.tp[0])
    require(name in NAMES and width>0 and len(rows)==len(owners.members)==width*len(owners.tp),
            'TEXT_GROUP')
    spec=TEXT_CONTRACTS[name]
    role=spec.role
    first=rows[0]
    plan=first['dispatch']
    roles.reviewed(plan,'q4',identities[0]['runtime']['text_type'])
    paths=roles.paths('q4',role,plan['axis'])
    require(paths and plan['paths']==list(paths) and plan['manifest']==roles.rules()[0]
            and len(plans(first))==len(operands(first))==len(paths)
            and plan['name']==name and plan['version']==spec.version,'TEXT_SCOPE')
    for path,point,operand in zip(paths,plans(first),operands(first),strict=True):
        _point(point,operand,role,path)
        require((point['heads'],point['kv_heads'])==(plan['heads'],plan['kv_heads']),'TEXT_HEAD_PARTITIONS')
    operand=first['replica']
    heads,kv=plan['heads'],plan['kv_heads']
    require(type(heads) is int and type(kv) is int and min(heads,kv)>0 and heads%width==0
            and (kv%width==0 or width%kv==0),'TEXT_HEAD_PARTITIONS')
    for i,(row,identity) in enumerate(zip(rows,identities,strict=True)):
        rank=owners.members[i]
        shard=i%width
        start=shard*kv//width
        expect=dict(layout='q_k_heads',q=[shard*heads//width,(shard+1)*heads//width],
                    kv=[start,start+max(1,kv//width)],dim=first['ownership']['dim'])
        require(tuple(local_group(identity))==owners.world and identity['runtime']==identities[0]['runtime']
                and identity['software']['sha256']==identities[0]['software']['sha256']
                and row['rank']==rank and row['boot']==owners.boots[i] and row['method']==METHOD
                and row['role']==role.key and row['site']==display(paths) and row['dispatch']==plan
                and row['replica']==operand and row['ownership']==expect
                and row['witness']==_witness(identity,row),'TEXT_REPLICA_MISMATCH')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[x['witness'] for x in rows]))


def _point(plan,operand,role,path):
    projection=plan.get('projection')
    require(plan['owner']==path.rsplit('.',1)[0]
            and plan['consumer']==role.reader('q4') and plan['parent_fused'] is False
            and type(plan['hot']) is bool and plan.get('interface')==text.TEXT_INTERFACE
            and isinstance(projection,dict) and set(projection)=={'fused_weights','shared_prepare','joint'}
            and all(type(v) is bool for v in projection.values())
            and (projection['joint'] or not projection['fused_weights']), 'TEXT_INTERFACE')
    require(len(operand['sha256'])==64 and all(c in '0123456789abcdef' for c in operand['sha256']),
            'TEXT_DIGEST')
    if role==NORM:
        require(len(operand['shape'])==1 and operand['shape'][0]>0 and operand['dtype']=='torch.bfloat16'
                and type(operand['epsilon']) is float and 0<operand['epsilon']<1,'TEXT_WEIGHT')
    else:
        require(len(operand['shape'])==2 and operand['shape'][1]>0 and operand['shape'][0]>0
                and operand['dtype'] in ('torch.float32','torch.bfloat16'),'TEXT_TABLE')


def _methods(runner,owner,role):
    rot=owner.rotary_emb
    return (runner.execute_model,runner.prepare_inputs,owner.forward,owner._project_qkv_gate,
            owner._main_fused_norm_rope_eligible,getattr(owner,text.JOINT,None),
            rot.forward,rot._forward_prepared,
            *((owner.q_norm.forward,owner.q_norm._forward_method,
               sys.modules[text.DEVICE_OP].DeviceOperator.npu_gemma_rms_norm) if role==NORM else ()))


class Inventory:
    """Device-local object references only. Discovery never issues a grant."""
    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and runner.batch_sharder is None
                and deployment(runner)==identity['runtime'],'TEXT_REPLICA_RUNTIME')
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.records={}
        self.errors={}
        self.points={}
        try:
            self.layers,self.kinds=roles.text_axis(runner,'q4')
            self.review=roles.axis_review('q4',identity['runtime']['text_type'],self.kinds)
        except (AttributeError,KeyError,ValueError,RuntimeError,TypeError) as exc:
            self.errors={role:'TEXT_AXIS_UNVERIFIED '+str(exc)[:120] for role in (NORM,ROTARY)}
            return
        for role in (NORM,ROTARY):
            try:
                self._bind(role)
            except (AttributeError,KeyError,ValueError,RuntimeError,TypeError) as exc:
                self.errors[role]=str(exc)[:140] or type(exc).__name__

    def _bind(self,role):
        runner,x=self.runner,self.identity
        paths=roles.paths('q4',role,self.kinds)
        require(paths,'TEXT_NO_LAYERS')
        points=[]
        dispatch=[]
        diagnostics=dict(measured=dict(self.runner_evidence.get('measured',{})),
                         unverified=list(self.runner_evidence.get('unverified',())))
        cfg=runner.vllm_config.model_config.hf_text_config
        geometry=None
        for path in paths:
            parent=path.rsplit('.',1)[0]
            owner=runner.model.get_submodule(parent)
            norm,rot=confirm_objects(owner,'norm_output' if role==NORM else 'previous_position')
            module=norm if role==NORM else rot
            require(runner.model.get_submodule(path) is module,'TEXT_OWNER')
            plan=text.dispatch(owner,role)
            evidence=plan.pop('upstream')
            diagnostics.setdefault('measured',{}).update(evidence.get('measured',{}))
            diagnostics['unverified']=sorted(set(diagnostics.get('unverified',()))|
                                             set(evidence.get('unverified',())))
            require(plan['parent_fused'] is False,'TEXT_PARENT_FUSED')
            shard=text.q4_heads(runner,owner,x)
            require(geometry is None or geometry==shard,'TEXT_HEAD_LAYOUT')
            geometry=shard
            plan.update(heads=cfg.num_attention_heads,kv_heads=cfg.num_key_value_heads,owner=parent)
            dispatch.append(plan)
            points.append((owner,module,rot,text.Q4Text._operand(module),_methods(runner,owner,role)))
        require(len({id(p[0]) for p in points})==len(points),'TEXT_OWNER_ALIAS')
        if role==NORM:
            norms={id(p[1]) for p in points}
            require(all(id(p[0].k_norm) not in norms for p in points),'TEXT_NORM_ALIAS')
        modules=tuple(p[1] for p in points)
        target=modules[0] if len(modules)==1 else modules
        plan=dict(dispatch[0],paths=list(paths),axis=list(self.kinds),manifest=roles.rules()[0],
                  geometry=self.review,
                  additional=dispatch[1:])
        facts=dict(rank=x['rank'],boot=x['boot'],site=display(paths),method=METHOD,role=role.key,
                   replica=ReplicaText.operands(target),dispatch=plan,ownership=geometry,upstream=diagnostics)
        self.points[role]=tuple(points)
        self.records[role]=(target,facts)

    def owns(self,role):
        r=self.runner
        cfg=r.vllm_config.model_config.hf_text_config
        paths=self.records[role][1]['dispatch']['paths']
        if (tuple(cfg.layer_types)!=self.kinds or cfg.num_hidden_layers!=len(self.kinds)
                or r.model.get_submodule(roles.rules()[1]['q4']['root']) is not self.layers):
            return False
        for path,(owner,module,rot,tensor,_) in zip(paths,self.points[role],strict=True):
            if not (r.model.get_submodule(path.rsplit('.',1)[0]) is owner and owner.rotary_emb is rot
                    and r.model.get_submodule(path) is module and text.Q4Text._operand(module) is tensor):
                return False
        return True

    def current(self,role):
        r,x=self.runner,self.identity
        require(role in self.records,self.errors.get(role,'TEXT_ROLE_UNAVAILABLE'))
        target,facts=self.records[role]
        require(self.boot==fingerprint(x) and r.batch_sharder is None and deployment(r)==x['runtime']
                and self.owns(role),'TEXT_BINDING_DRIFT')
        _,hot=text.capability_state(sys.modules[text.QSA],sys.modules[text.CAPS],sys.modules[text.DEVICE])
        for (a,module,rot,tensor,methods),plan,operand in zip(
                self.points[role],plans(facts),operands(facts),strict=True):
            require(_methods(r,a,role)==methods
                    and getattr(module,'variance_epsilon',None)==operand['epsilon']
                    and text.projection_mode(a)==plan['projection']
                    and (role!=NORM or a.q_norm is module and all(a.k_norm is not p[1] for p in self.points[role]))
                    and a.use_fused_qk_norm_rope_gate is False
                    and text.q4_heads(r,a,x)==facts['ownership'],'TEXT_BINDING_DRIFT')
            require(hot is plan['hot'],'TEXT_CAPABILITY_DRIFT')
        return target,facts

    def target(self,name):
        require(name in NAMES,'TEXT_REPLICA_SCOPE')
        spec=TEXT_CONTRACTS[name]
        module,record=self.current(spec.role)
        facts=dict(record,dispatch=dict(record['dispatch'],name=name,version=spec.version))
        if spec.mode=='position_clip':
            require(self.identity['runtime']['max_model_len']>spec.gain and
                    all(o['shape'][0]>spec.gain for o in operands(facts)),'TEXT_TRIGGER_OUTSIDE_CAPACITY')
        facts['witness']=_witness(self.identity,facts)
        return facts,module

    def discovery(self,names):
        items={}
        for name in names:
            try:
                facts,_=self.target(name)
                items[name]=dict(facts,candidate_only=True,reason=(
                    'LAYER_AXIS_UNVERIFIED' if self.review['different'] else 'DP2_READ_ONLY'))
            except (KeyError,ValueError,AttributeError,RuntimeError,TypeError) as exc:
                items[name]=dict(candidate_only=False,reason=str(exc)[:180])
        return items

    def resolve(self,name,boots):
        x=self.identity
        facts,module=self.target(name)
        require(not self.review['different'],'LAYER_AXIS_UNVERIFIED')
        token=permit(name,facts['witness'],x['rank'],local_group(x),boots)
        return dict(facts,permit=token),module,ReplicaText


class _Operand(PreparedText):
    def in_step(self):
        # Prepared tables or wrappers can be shared. Only the selected owner's
        # projection may consume our change, and only once per real step.
        return super().in_step() and self.live.inside and not self.live.fused

    def frame(self,n):
        live=self.live
        require(not live.closed and live.axis is not None,'TEXT_ALREADY_READ')
        require(live.frame is live.prepared_frame and type(n) is int and
                n>=live.info[1] and live.axis.get('physical',n)==n,'TEXT_AXIS_DRIFT')
        return live.info

    def record_mapping(self,positions,donors,spans):
        import torch
        # Keep actual table read coordinates at the boundary and both span
        # ends, even when the original request crosses scheduler chunks.
        self.pending_clip=None
        retained=len(self.live.sources)<MAX_STEPS
        watch=(self.mode=='position_clip' and
               'first_clip' not in self.live.totals[self.live.active_index])
        if not retained:
            if not watch:
                return
            # Even identical table values can have distinct source rows.
            # Check the common valid position axis once per step, never padding.
            axis=self.live.axis
            if '_clip' not in axis:
                axis['_clip']=bool((positions[..., :spans[-1].stop]==self.live.spec.gain).any())
            if not axis['_clip']:
                return
        rows=[]
        for s in spans:
            sl=slice(s.start,s.stop)
            p=positions[...,sl].reshape(-1,s.stop-s.start)[0]
            d=donors[...,sl].reshape(-1,s.stop-s.start)[0]
            first,last=int(p[0]),int(p[-1])
            selected={first,last}
            if self.mode=='position_clip':
                edge=self.live.spec.gain
                selected.update(k for k in (edge-1,edge,edge+1) if first<=k<=last)
            if positions.ndim==2 and torch.equal(positions[...,sl],donors[...,sl]):
                rows.append([[first,int(d[0])],[last,int(d[-1])]])
            else:
                rows.append([[k,int(d[k-first])] for k in sorted(selected)])
        axis=self.live.axis
        if retained:
            require(axis.get('mapped',rows)==rows,'TEXT_POSITION_DISAGREEMENT')
            axis['mapped']=rows
        if watch:
            for j,pairs in enumerate(rows):
                if any(p==edge for p,_ in pairs):
                    # Independent of prefix sampling. Commit only after the real
                    # reader returns successfully and its borrowed view is restored.
                    self.pending_clip=dict(step=len(self.live.sources)+self.live.omitted+1,
                                           request=axis['requests'][j],slot=axis['slots'][j],
                                           count=axis['counts'][j],pairs=pairs)
                    break

    def record_read(self,info,n,output,metrics,source):
        require(not self.live.closed and self.live.axis is not None,'TEXT_DUPLICATE_READER')
        super().record_read(info,n,output,metrics,source)
        axis=self.live.axis
        require(axis.get('physical',n)==n,'TEXT_AXIS_DRIFT')
        i=self.live.active_index
        point=self.live.totals[i]
        if self.mode=='position_clip' and self.pending_clip is not None:
            point['first_clip']=self.pending_clip
            self.pending_clip=None
        point['reads']+=1
        point['changed_rows']+=metrics['changed_rows']
        if len(self.live.paths)>1:
            axis.setdefault('edges',[]).append([i,metrics['changed'],metrics['changed_rows']])
        axis.update(physical=n,changed=axis.get('changed',0)+metrics['changed'],
                    changed_rows=axis.get('changed_rows',0)+metrics['changed_rows'])
        self.live.closed=True


class ReplicaText(text.Q4Text):
    """Same arithmetic, same Q/K reader and byte audit as the original single-engine adapter."""
    joins_dummy = True
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        require(type(inventory) is Inventory and inventory.runner is runner and not measure
                and inventory.current(spec.role)[0] is module,'TEXT_REPLICA_OWNER')
        self._init_schedule(runner,module,inventory,spec,measure)
        self.points=inventory.points[spec.role]
        self.dispatches=plans(inventory.records[spec.role][1])
        self.parent_paths=tuple(site.rsplit('.',1)[0] for site in
                                inventory.records[spec.role][1]['dispatch']['paths'])
        self.paths=tuple(_Operand(self,row[0]) for row in self.points)
        self.owner=self.points[0][0]
        self.path=self.paths[0]
        self.inside=self.fused=False
        self.fused_steps=self.joint_steps=0
        self.active_index=None
        self.visited=set()
        self.totals=[dict(site=p,reads=0,changed_rows=0) for p in inventory.records[spec.role][1]['dispatch']['paths']]
        self.closed=False
        self.axis=self.info=self.prepared_frame=None
        self.sources=[]
        self.omitted=self.dummy=self.empty=0

    @staticmethod
    def operands(module):
        if not isinstance(module,tuple):
            return text.Q4Text.operands(module)
        # Shared caches and modules are checked once, but retain their logical reader edges.
        snapshots={}
        points=[]
        for obj in module:
            tensor=text.Q4Text._operand(obj)
            if id(tensor) not in snapshots:
                snapshots[id(tensor)]=text.Q4Text.operands(obj)
            points.append(dict(snapshots[id(tensor)],epsilon=getattr(obj,'variance_epsilon',None)))
        return dict(by_site=points)

    def bound(self):
        if self.active_index is None:
            return self.ops.owns(self.spec.role)
        a,m,rot,t,_=self.points[self.active_index]
        return (self.runner.model.get_submodule(self.parent_paths[self.active_index]) is a
                and a.rotary_emb is rot and (self.spec.role==ROTARY or a.q_norm is m is self.path.norm)
                and self._operand(m) is t)

    def attach(self):
        require(not self.pins and not self.steps,'D032_ALREADY_ATTACHED')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            installed=set()
            for i,(a,module,rot,*_) in enumerate(self.points):
                self._bind(a,'_main_fused_norm_rope_eligible',self.observe_branch)
                hooks=(((module,'forward','normalize'),(rot,'forward','read_normalized'))
                       if self.spec.role==NORM else ((rot,'_forward_prepared','rotate'),))
                for obj,key,action in hooks:
                    if (id(obj),key) not in installed:
                        self._bind(obj,key,self._reader(obj,action))
                        installed.add((id(obj),key))
                if callable(getattr(a,text.JOINT,None)):
                    self._bind(a,text.JOINT,self._project(i,True))
                self._bind(a,'_project_qkv_gate',self._project(i,False))
        except Exception:
            self.detach()
            raise

    def _reader(self,module,action):
        # A shared rotary object can be invoked by unrelated projections.
        def call(base,*args,**kw):
            if getattr(self,'joint_active',False) and PreparedText.in_step(self.path):
                self.path.failure(ValueError('TEXT_JOINT_READER_DRIFT'))
                return base(*args,**kw)
            if not self.path.in_step():
                return base(*args,**kw)
            expected=self.path.norm if action=='normalize' else self.path.rot
            if module is not expected:
                self.path.failure(ValueError('TEXT_READER_OWNER'))
                return base(*args,**kw)
            return getattr(self.path,action)(base,*args,**kw)
        return call

    def _project(self,index,joint):
        def call(base,*args,**kw):
            if not PreparedText.in_step(self.path):
                return base(*args,**kw)
            require(self.active_index is None and self.pending is None,'TEXT_NESTED_PROJECTION')
            if self.first_failure:
                return base(*args,**kw)
            if index in self.visited or index!=len(self.visited):
                reason='TEXT_DUPLICATE_PROJECTION' if index in self.visited else 'TEXT_PROJECTION_ORDER'
                self.path.failure(ValueError(reason))
                return base(*args,**kw)
            self.active_index=index
            self.visited.add(index)
            self.path=self.paths[index]
            self.owner=self.points[index][0]
            self.closed=self.fused=self.path.refused=False
            count=self.stats.counts['failed']
            try:
                result=(self.observe_joint if joint else self.project)(base,*args,**kw)
                if self.pending is not None:
                    self.path.failure(ValueError('TEXT_NORM_NOT_CONSUMED'))
                elif not self.closed and self.stats.counts['failed']==count:
                    self.path.failure(ValueError('TEXT_REPLICA_NO_READER'))
                return result
            finally:
                self.active_index=None
                self.pending=None
        return call

    def execute(self,base,scheduler_output,*args,**kwargs):
        require(self.thread is self.frame is self.pending is self.axis is None and not self.inside,
                'TEXT_REENTRY')
        call=self.ops.signature.bind(scheduler_output,*args,**kwargs)
        call.apply_defaults()
        dummy=call.arguments['dummy_run']
        require(type(dummy) is bool and call.arguments['is_profile'] is False,'TEXT_PROFILE')
        if dummy or scheduler_output.total_num_scheduled_tokens==0:
            if dummy:
                self.dummy+=1
            else:
                require(not scheduler_output.num_scheduled_tokens,'TEXT_EMPTY')
                self.empty+=1
            return base(scheduler_output,*args,**kwargs)
        self.closed=False
        self.visited.clear()
        try:
            result=super().execute(base,scheduler_output,*args,**kwargs)
            if len(self.visited)!=len(self.paths) and not self.first_failure:
                self.path.failure(ValueError('TEXT_REPLICA_NO_READER'))
            if not self.first_failure and self.axis is not None and self.axis.get('joint_excluded'):
                excluded=self.axis['joint_excluded']
                visible=[i for i in range(len(self.paths)) if i not in excluded]
                if (self.spec.role!=NORM or excluded!=sorted(set(excluded))
                        or self.joint_steps!=getattr(self,'joint_excluded',0)
                        or [e[0] for e in self.axis.get('edges',())]!=visible):
                    self.path.failure(ValueError('TEXT_JOINT_SCOPE'))
            return result
        finally:
            if self.axis is not None:
                if len(self.sources)<MAX_STEPS:
                    self.sources.append(self.axis)
                else:
                    self.omitted+=1
            self.axis=self.info=self.prepared_frame=None

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is None:
            return batch
        rows,planned=self.frame
        n=scheduler_output.total_num_scheduled_tokens
        spans=local_spans(rows,planned,n)
        slots=[rows['request_to_state_slot'][s.sequence] for s in spans]
        capacity=self.ops.identity['runtime']['capacity']
        require(sum(s.stop-s.start for s in spans)==n and len(set(slots))==len(spans)
                and all(type(k) is int and 0<=k<capacity for k in slots),'TEXT_VALID_AXIS')
        self.prepared_frame=self.frame
        self.info=self.path.frame_info(spans)
        self.axis=dict(counts=[s.stop-s.start for s in spans],slots=slots,
                       requests=[hashlib.sha256(s.sequence.encode()).hexdigest() for s in spans])
        return batch

    def report(self):
        return dict(super().report(),points=[dict(p) for p in self.totals],
                    replica_axis=dict(engine=self.ops.identity['replica']['engine'],
                    dummy=self.dummy,no_forward=self.empty,omitted=self.omitted,steps=list(self.sources)))
