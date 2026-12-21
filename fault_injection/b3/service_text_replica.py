"""Pinned Qwen4 Q-norm and prepared RoPE paths in the dedicated two-engine service.

One declared attention owner, per-replica scheduling. Never replace a fused
kernel with a decomposed one or join requests across engines in the forward.
"""
import hashlib
import sys

from . import service_text as text
from .environment import fingerprint
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import TEXT_CONTRACTS, ROTARY, NORM
from .service_prepared_text import PreparedText, confirm_objects
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require

NAMES=tuple(TEXT_CONTRACTS)
METHOD='Q4Text.replica.1'
MAX_STEPS=96


def site(role):
    require(role in (NORM,ROTARY),'TEXT_ROLE')
    return text.OWNER+('.q_norm' if role==NORM else '.rotary_emb')


def _witness(identity,facts):
    return location_identity(identity,facts['site'],METHOD,facts['ownership'],
                             dict(operands=facts['replica'],dispatch=facts['dispatch'],
                                  group=identity['replica']))


def verify_sites(rows,owners,identities,name):
    """Validate both TP partitions independently, then compare equal DP columns."""
    owners.verify_identities(identities)
    width=len(owners.tp[0])
    require(name in NAMES and width in (1,2) and len(rows)==len(owners.members)==width*2,
            'TEXT_GROUP')
    spec=TEXT_CONTRACTS[name]
    role=spec.role
    first=rows[0]
    plan=first['dispatch']
    require(plan['name']==name and plan['version']==spec.version and plan['owner']==text.OWNER
            and plan['consumer']==role.reader('q4') and plan['parent_fused'] is False
            and type(plan['hot']) is bool and plan['qsa'] in text.PATHS
            and plan['sources']=={**text.COMMON,**(text.NORM_DEPS if role==NORM else {})},
            'TEXT_SOURCE')
    operand=first['replica']
    require(len(operand['sha256'])==64 and all(c in '0123456789abcdef' for c in operand['sha256']),
            'TEXT_DIGEST')
    if role==NORM:
        require(operand['shape']==[256] and operand['dtype']=='torch.bfloat16'
                and type(operand['epsilon']) is float and 0<operand['epsilon']<1,'TEXT_WEIGHT')
    else:
        require(len(operand['shape'])==2 and operand['shape'][1]==64 and operand['shape'][0]>0
                and operand['dtype'] in ('torch.float32','torch.bfloat16'),'TEXT_TABLE')
    heads,kv=plan['heads'],plan['kv_heads']
    require(type(heads) is int and type(kv) is int and min(heads,kv)>0 and heads%width==0
            and (kv%width==0 or width%kv==0),'TEXT_HEAD_PARTITIONS')
    for i,(row,identity) in enumerate(zip(rows,identities,strict=True)):
        rank=owners.members[i]
        shard=i%width
        start=shard*kv//width
        expect=dict(layout='q_k_heads',q=[shard*heads//width,(shard+1)*heads//width],
                    kv=[start,start+max(1,kv//width)],dim=256)
        require(tuple(local_group(identity))==owners.world and identity['runtime']==identities[0]['runtime']
                and identity['software']['sha256']==identities[0]['software']['sha256']
                and row['rank']==rank and row['boot']==owners.boots[i] and row['method']==METHOD
                and row['role']==role.key and row['site']==site(role) and row['dispatch']==plan
                and row['replica']==operand and row['ownership']==expect
                and row['witness']==_witness(identity,row),'TEXT_REPLICA_MISMATCH')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[x['witness'] for x in rows]))


def _methods(runner,owner,role):
    rot=owner.rotary_emb
    return (runner.execute_model,runner.prepare_inputs,owner.forward,owner._project_qkv_gate,
            owner._main_fused_norm_rope_eligible,rot.forward,rot._forward_prepared,
            *((owner.q_norm.forward,owner.q_norm._forward_method) if role==NORM else ()))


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
        self.owner=runner.model.get_submodule(text.OWNER)
        self.records={}
        self.errors={}
        for role in (NORM,ROTARY):
            try:
                self._bind(role)
            except (AttributeError,KeyError,ValueError,RuntimeError,TypeError) as exc:
                self.errors[role]=str(exc)[:140] or type(exc).__name__

    def _bind(self,role):
        runner,x,owner=self.runner,self.identity,self.owner
        norm,rot=confirm_objects(owner,'norm_output' if role==NORM else 'previous_position')
        module=norm if role==NORM else rot
        require(runner.model.get_submodule(site(role)) is module,'TEXT_OWNER')
        plan=text.dispatch(owner,role)
        require(plan['parent_fused'] is False,'TEXT_PARENT_FUSED')
        geometry=text.q4_heads(runner,owner,x)
        cfg=runner.vllm_config.model_config.hf_text_config
        plan.update(heads=cfg.num_attention_heads,kv_heads=cfg.num_key_value_heads,owner=text.OWNER)
        value=text.Q4Text._operand(module)
        facts=dict(rank=x['rank'],boot=x['boot'],site=site(role),method=METHOD,role=role.key,
                   replica=text.Q4Text.operands(module),dispatch=plan,ownership=geometry)
        self.records[role]=(module,rot,value,_methods(runner,owner,role),facts)

    def current(self,role):
        r,x,a=self.runner,self.identity,self.owner
        require(role in self.records,self.errors.get(role,'TEXT_ROLE_UNAVAILABLE'))
        module,rot,tensor,methods,facts=self.records[role]
        require(self.boot==fingerprint(x) and r.batch_sharder is None and deployment(r)==x['runtime']
                and r.model.get_submodule(text.OWNER) is a and a.rotary_emb is rot
                and r.model.get_submodule(facts['site']) is module
                and text.Q4Text._operand(module) is tensor and _methods(r,a,role)==methods
                and getattr(module,'variance_epsilon',None)==facts['replica']['epsilon']
                and a.use_fused_qk_norm_rope_gate is False
                and text.q4_heads(r,a,x)==facts['ownership'],'TEXT_BINDING_DRIFT')
        _,hot=text.capability_state(sys.modules[text.QSA],sys.modules[text.CAPS],sys.modules[text.DEVICE])
        require(hot is facts['dispatch']['hot'],'TEXT_CAPABILITY_DRIFT')
        return module,facts

    def target(self,name):
        require(name in NAMES,'TEXT_REPLICA_SCOPE')
        spec=TEXT_CONTRACTS[name]
        module,record=self.current(spec.role)
        facts=dict(record,upstream=self.runner_evidence,
                   dispatch=dict(record['dispatch'],name=name,version=spec.version))
        if spec.mode=='position_clip':
            require(self.identity['runtime']['max_model_len']>spec.gain and
                    facts['replica']['shape'][0]>spec.gain,'TEXT_TRIGGER_OUTSIDE_CAPACITY')
        facts['witness']=_witness(self.identity,facts)
        return facts,module

    def discovery(self,names):
        items={}
        for name in names:
            try:
                facts,_=self.target(name)
                items[name]=dict(facts,candidate_only=True,reason='DP2_READ_ONLY')
            except (KeyError,ValueError,AttributeError,RuntimeError,TypeError) as exc:
                items[name]=dict(candidate_only=False,reason=str(exc)[:180])
        return items

    def resolve(self,name,boots):
        x=self.identity
        facts,module=self.target(name)
        token=permit(name,facts['witness'],x['rank'],local_group(x),boots)
        return dict(facts,permit=token),module,ReplicaText


class _Operand(PreparedText):
    def in_step(self):
        # Prepared tables or wrappers can be shared. Only the selected owner's
        # projection may consume our change, and only once per real step.
        return super().in_step() and self.live.inside and not self.live.fused

    def frame(self,n):
        info=super().frame(n)
        require(not self.live.closed and self.live.axis is not None,'TEXT_ALREADY_READ')
        return info

    def record_mapping(self,positions,donors,spans):
        # Keep actual table read coordinates at the boundary and both span
        # ends, even when the original request crosses scheduler chunks.
        if len(self.live.sources)>=MAX_STEPS:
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
            rows.append([[k,int(d[k-first])] for k in sorted(selected)])
        self.live.axis['mapped']=rows

    def record_read(self,info,n,output,metrics,source):
        require(not self.live.closed and self.live.axis is not None,'TEXT_DUPLICATE_READER')
        super().record_read(info,n,output,metrics,source)
        self.live.axis.update(physical=n,changed=metrics['changed'],changed_rows=metrics['changed_rows'])
        self.live.closed=True


class ReplicaText(text.Q4Text):
    """Same arithmetic, same Q/K reader and byte audit as the original single-engine adapter."""
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        require(type(inventory) is Inventory and inventory.runner is runner and not measure
                and inventory.current(spec.role)[0] is module,'TEXT_REPLICA_OWNER')
        super().__init__(runner,module,inventory,spec)
        self.path=_Operand(self,self.owner)
        self.inside=self.fused=self.closed=False
        self.axis=None
        self.sources=[]
        self.omitted=self.dummy=self.empty=0

    def attach(self):
        try:
            super().attach()
            self._bind(self.owner,'_project_qkv_gate',self.project)
        except Exception:
            if self.pins:
                self.detach()
            raise

    def project(self,base,*args,**kwargs):
        if not PreparedText.in_step(self.path):
            return base(*args,**kwargs)
        require(not self.inside,'TEXT_NESTED_PROJECTION')
        self.inside=True
        try:
            return base(*args,**kwargs)
        finally:
            self.inside=False

    def observe_branch(self,base,*args,**kwargs):
        result=base(*args,**kwargs)
        if PreparedText.in_step(self.path) and result and not self.fused:
            self.fused=True
            self.fused_steps+=1
            self.path.failure(ValueError('TEXT_FUSED_REQUIRES_SEPARATE_CONSUMER'))
        return result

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
        self.fused=self.closed=False
        try:
            result=super().execute(base,scheduler_output,*args,**kwargs)
            if not self.closed and not self.first_failure:
                self.path.failure(ValueError('TEXT_REPLICA_NO_READER'))
            return result
        finally:
            if self.axis is not None:
                if len(self.sources)<MAX_STEPS:
                    self.sources.append(self.axis)
                else:
                    self.omitted+=1
            self.axis=None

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
        self.axis=dict(counts=[s.stop-s.start for s in spans],slots=slots,
                       requests=[hashlib.sha256(s.sequence.encode()).hexdigest() for s in spans])
        return batch

    def report(self):
        return dict(super().report(),replica_axis=dict(engine=self.ops.identity['replica']['engine'],
                    dummy=self.dummy,no_forward=self.empty,omitted=self.omitted,steps=list(self.sources)))
