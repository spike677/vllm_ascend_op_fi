"""Local QSA main pages and GDN recurrent state under one service-wide DP2 grant."""
import hashlib
import sys
from pathlib import PurePosixPath

from . import service_gdn as gdn, service_qsa_cache as kv, service_text as text
from .environment import fingerprint
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import CONTRACTS, ALIAS, ALIAS_NAME, MAIN_CACHE, ADDRESS_NAME
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require


NAMES=('b3.row14.key_integer_quant.token_post',ALIAS_NAME,ADDRESS_NAME,'b3.row41.kv_tail_corruption')
MAX_STEPS=96
MAX_EDGES=512


def _site(role):
    return gdn.SITE if role==ALIAS else kv.OWNER


def _proof(identity,x):
    return location_identity(identity,x['site'],x['method'],x['ownership'],
        dict(operands=x['replica'],dispatch=x['dispatch'],group=identity['replica']))


def _ints(xs):
    return all(type(n) is int and n>0 for n in xs)


def _columns(geometry,width,i,plan):
    conv,state=geometry['conv'],geometry['ssm']
    local=plan['local']
    require(len(local)==3 and _ints(local) and local[0]==local[1] and
            len(conv)==3 and len(state)==4 and _ints(conv+state) and conv[0]==state[0]>1 and
            conv[1]==plan['kernel_width']-1 and conv[2]==sum(local) and
            state[1]*state[2]==local[2] and geometry['stride'][1:]==[conv[2],1] and
            geometry['stride'][0]>=conv[1]*conv[2] and geometry['conv_dtype']=='torch.bfloat16' and
            geometry['ssm_dtype']=='torch.float32' and plan['global_columns']==[width*d for d in local],
            'CACHE_STATE_LAYOUT')
    return dict(layout='gdn_qkv_columns',columns=[[i*d,(i+1)*d] for d in local])


def _heads(geometry,width,i,plan):
    q,k=plan['heads'],plan['kv_heads']
    shape=geometry['shape']
    require(_ints((q,k)) and q%width==0 and (k%width==0 or width%k==0)
            and len(shape)==4 and _ints(shape) and shape[0]>1
            and shape[1:]==[128,max(1,k//width),256] and geometry['dtype']=='torch.bfloat16',
            'CACHE_HEAD_LAYOUT')
    for axis in ('key','value'):
        stride=geometry[axis]
        require(len(stride)==4 and stride[-1]==1 and (shape[2]==1 or stride[2]==shape[3])
                and stride[1]>=shape[2]*shape[3] and stride[0]>=shape[1]*stride[1],'CACHE_STRIDE')
    start=i*k//width
    return dict(layout='q_k_heads',q=[i*q//width,(i+1)*q//width],
                kv=[start,start+shape[2]],dim=256)


def verify_sites(rows,owners,identities,name):
    owners.verify_identities(identities)
    width=len(owners.tp[0])
    require(name in NAMES and width in (1,2) and len(rows)==len(owners.members)==width*2,
            'CACHE_REPLICA_COUNT')
    spec=CONTRACTS[name]
    role=spec.role
    ref=rows[0]['dispatch']
    alias=role==ALIAS
    method='ReplicaAlias' if alias else 'ReplicaCache'
    require(ref['name']==name and ref['mode']==spec.mode and ref['gain']==spec.gain and
            ref['version']==spec.version and ref['reader']==role.reader('q4'),'CACHE_ROLE')
    if alias:
        require(ref['sources']==gdn.SOURCES and ref['native']['sha256']==gdn.LAUNCHER and
                PurePosixPath(ref['native']['path']).is_absolute() and
                PurePosixPath(ref['native']['path']).name=='libfla_npu_stable.so' and
                ref['core']==dict(layer=gdn.BASE+'.QwenGatedDeltaNetAttention',patch=gdn.PATCH,
                                 core=gdn.GDN+'.AscendGatedDeltaNetAttention._forward_core'),'CACHE_GDN_PROVIDER')
    else:
        require(ref['qsa'] in text.PATHS and ref['sources']==text.COMMON and
                ref['cache_sources']==kv.SOURCES and ref['compress_ratio']==4 and
                ref['page_size']==128 and ref['consumer']==role.reader('q4') and
                ref['writers']==['independent','lightning_v2'] and
                all(type(ref[k]) is bool for k in ('hot','parent_fused','fuse_indexer')),'CACHE_QSA_PROVIDER')
    for i,(r,x) in enumerate(zip(rows,identities,strict=True)):
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and r['boot']==owners.boots[i] and r['rank']==owners.members[i] and r['dispatch']==ref
                and r['role']==role.key and r['site']==_site(role) and r['method']==method,'CACHE_REPLICA_SITE')
        # Different engines can have different local pool sizes. They must own
        # the same partition of heads/columns at the same TP coordinate.
        partition=(_columns if alias else _heads)(r['replica'],width,i%width,ref)
        require(r['ownership']==partition and r['witness']==_proof(x,r),'CACHE_REPLICA_SHARD')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[x['witness'] for x in rows]))

def _members(runner,owner,role):
    funcs=(runner.execute_model,runner.prepare_inputs,owner.forward)
    if role==ALIAS:
        module=sys.modules[gdn.GDN]
        stable=sys.modules[gdn.STABLE]
        return funcs+(owner._forward_core,module.causal_conv1d_update,getattr(stable,gdn.UPDATE),
                      str(getattr(stable,'_loaded_path',None)),runner.compilation_config.static_forward_context.get(gdn.SITE))
    return funcs+(owner._run_qsa,owner.impl,owner.impl.do_kv_cache_update,owner.impl.forward,
                  owner.impl._dispatch_qsa,owner.indexer.forward,owner.indexer._select,
                  sys.modules[kv.LI].pack_qsa_group_indices_npu,sys.modules[kv.GBSA].generic_block_sparse_attention,
                  owner.fuse_indexer_projection,owner.indexer.compress_ratio,owner.indexer.skip_topk)


class Inventory:
    """Cache only object identity, layout and branch witnesses. Never copy entire pools."""
    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and runner.batch_sharder is None
                and deployment(runner)==identity['runtime'],'CACHE_RUNNER')
        self.runner,self.identity=runner,identity
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.boot=fingerprint(identity)
        self.records={}
        self.errors={}
        self.pending=None
        for role in (MAIN_CACHE,ALIAS):
            try:
                self._bind(role)
            except (AttributeError,KeyError,ValueError,RuntimeError,OSError,TypeError,IndexError) as exc:
                self.errors[role]=str(exc)[:140] or type(exc).__name__
                if role==ALIAS and self.errors[role]=='ALIAS_LAUNCHER_NOT_LOADED':
                    try:
                        obj=runner.model.get_submodule(gdn.SITE)
                        refs=tuple(obj.kv_cache[:2])
                        self.pending=(obj,refs,_pool(refs),_members(runner,obj,ALIAS))
                    except (AttributeError,KeyError,ValueError,RuntimeError,TypeError,IndexError) as problem:
                        self.errors[role]=str(problem)[:140] or 'CACHE_ALIAS_PIN'

    def _after_decode(self):
        # Only the native launcher may appear after startup. Keep the object,
        # callables, backing tensors and model generation from the cold bind.
        if self.pending is None:
            return
        stable=sys.modules[gdn.STABLE]
        if getattr(stable,'_loaded_path',None) is None:
            return
        obj,refs,pool,cold=self.pending
        r=self.runner
        live=_members(r,obj,ALIAS)
        require(self.boot==fingerprint(self.identity) and deployment(r)==self.identity['runtime']
                and r.model.get_submodule(gdn.SITE) is obj and live[:-2]==cold[:-2] and live[-1] is cold[-1]
                and all(a is b for a,b in zip(obj.kv_cache[:2],refs,strict=True))
                and _pool(refs)==pool,'CACHE_ALIAS_PIN')
        gdn.actual_entry(sys.modules[gdn.GDN].causal_conv1d_update,sys.modules[gdn.FLA],stable,executed=True)
        self._bind(ALIAS)
        self.pending=None
        del self.errors[ALIAS]

    def _bind(self,role):
        r,x=self.runner,self.identity
        if role==ALIAS:
            import torch_npu
            self.get_npu_format=torch_npu.get_npu_format
            facts,owner,fn=gdn.select_gdn(r,x)
            require(fn is gdn.Q4Alias,'CACHE_GDN_BINDING')
            facts['dispatch'].update(global_columns=[owner.key_dim,owner.key_dim,owner.value_dim])
            adapter=ReplicaAlias
        else:
            facts,owner,fn=kv.cache_candidate(r,x,role)
            require(fn is kv.QsaCache,'CACHE_QSA_BINDING')
            cfg=r.vllm_config.model_config.hf_text_config
            facts['dispatch'].update(heads=cfg.num_attention_heads,kv_heads=cfg.num_key_value_heads)
            adapter=ReplicaCache
        refs=tuple(owner.kv_cache[:2])
        self.records[role]=(owner,refs,_pool(refs),_members(r,owner,role),facts,adapter)

    def current(self,role):
        require(role in self.records,self.errors.get(role,'CACHE_UNBOUND'))
        obj,refs,pool,funcs,facts,adapter=self.records[role]
        r,x=self.runner,self.identity
        require(self.boot==fingerprint(x) and r.batch_sharder is None and deployment(r)==x['runtime']
                and r.model.get_submodule(_site(role)) is obj and _members(r,obj,role)==funcs
                and all(a is b for a,b in zip(obj.kv_cache[:2],refs,strict=True)) and _pool(refs)==pool
                and adapter.operands(obj)==facts['replica'],'CACHE_BINDING_DRIFT')
        if role==ALIAS:
            gdn.layout(*refs)
            require(obj.tp_size==len(x['tp']) and [obj.key_dim,obj.key_dim,obj.value_dim]==
                    facts['dispatch']['global_columns'],'CACHE_ALIAS_CHANGED')
        else:
            _,hot=text.capability_state(sys.modules[text.QSA],sys.modules[text.CAPS],sys.modules[text.DEVICE])
            require(text.q4_heads(r,obj,x)==facts['ownership'] and hot is facts['dispatch']['hot']
                    and obj.use_fused_qk_norm_rope_gate is facts['dispatch']['parent_fused'],'CACHE_QSA_CHANGED')
        return obj,facts,adapter

    def target(self,name):
        require(name in NAMES,'CACHE_SCOPE')
        spec=CONTRACTS[name]
        module,base,adapter=self.current(spec.role)
        facts=dict(base,upstream=self.runner_evidence,rank=self.identity['rank'],boot=self.identity['boot'],method=adapter.__name__,
                   dispatch=dict(base['dispatch'],name=name,mode=spec.mode,
                   version=spec.version,gain=spec.gain,reader=spec.role.reader('q4')))
        facts['witness']=_proof(self.identity,facts)
        return facts,module,adapter

    def discovery(self,names):
        items={}
        for name in names:
            try:
                if name==ALIAS_NAME:
                    self._after_decode()
                facts,_,_=self.target(name)
                items[name]=dict(facts,candidate_only=True,reason='DP2_READ_ONLY')
            except (KeyError,AttributeError,ValueError,RuntimeError,TypeError,IndexError,OSError) as exc:
                items[name]=dict(candidate_only=False,reason=str(exc)[:180])
        return items

    def resolve(self,name,boots):
        facts,module,adapter=self.target(name)
        x=self.identity
        return dict(facts,permit=permit(name,facts['witness'],x['rank'],local_group(x),boots)),module,adapter


def after_decode(view,listing):
    """Join an unarmed catalogue to its immutable startup view, per worker."""
    ids=view['identity']
    ranks=view['members']
    require(listing['exit_code']==0 and listing['service']==view['frontend']['run'] and
            listing['identity']==ids and not listing['inflight'] and listing['active_key'] is None and
            listing['qualification_granted'] is False and
            [r['rank'] for r in listing['ranks'] if r['ok'] is True]==ranks and
            len(listing['ranks'])==len(set(ranks))==len(ranks) and
            {str(r) for r in ranks}==set(listing['sites'][ALIAS_NAME]['candidates']),'CACHE_REFRESH_ROSTER')
    updated=[]
    for cold,identity in zip(view['sites'],ids,strict=True):
        require(cold['ok'] is True and cold['rank']==identity['rank'] and cold['boot']==identity['boot']
                and cold['run']==listing['service'],'CACHE_REFRESH_BOOT')
        sites={}
        for name in NAMES:
            seen=listing['sites'][name]
            require(set(seen)=={'candidates','reason'} and seen['reason']=='DP2_READ_ONLY'
                    and set(seen['candidates'])==set(map(str,ranks)),'CACHE_REFRESH_SCOPE')
            prior=cold['sites'][name]
            current=seen['candidates'][str(cold['rank'])]
            require('permit' not in current and (current==prior or name==ALIAS_NAME and
                    prior==dict(candidate_only=False,reason='ALIAS_LAUNCHER_NOT_LOADED')),
                    'CACHE_REFRESH_DRIFT')
            sites[name]=current
        updated.append(dict(cold,sites=sites))
    return dict(view,sites=updated)


def unavailable(view):
    return {n:[s['sites'][n]['reason'] for s in view['sites']] for n in NAMES
            if any(s['sites'][n].get('candidate_only') is not True for s in view['sites'])}


def _pool(refs):
    return tuple((t.data_ptr(),t.device,t.dtype,t.stride(),tuple(t.shape)) for t in refs)

class _Frame:
    """Only per-request coordinates and local slots. No state values retained for reporting."""
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        require(type(inventory) is Inventory and inventory.runner is runner and not measure
                and inventory.current(spec.role)[0] is module,'CACHE_TARGET')
        super().__init__(runner,module,inventory,spec)
        self.axis=None
        self.entries=[]
        self.dummy=self.empty=self.omitted=self.samples=0

    def execute(self,base,scheduler_output,*args,**kwargs):
        require(self.axis is self.thread is self.frame is self.pending is None,'CACHE_REENTRY')
        call=self.ops.signature.bind(scheduler_output,*args,**kwargs)
        call.apply_defaults()
        dummy=call.arguments['dummy_run']
        require(type(dummy) is bool and call.arguments['is_profile'] is False,'CACHE_PROFILE')
        if dummy or scheduler_output.total_num_scheduled_tokens==0:
            if dummy:
                self.dummy+=1
            else:
                require(not scheduler_output.num_scheduled_tokens,'CACHE_EMPTY')
                self.empty+=1
            return base(scheduler_output,*args,**kwargs)
        step=self.steps
        try:
            out=super().execute(base,scheduler_output,*args,**kwargs)
            if self.axis is None or self.steps!=step+1 or not self.seen:
                self.first_failure=self.first_failure or 'CACHE_NO_LAYER'
            elif self.samples+len(self.axis['requests'])<=MAX_EDGES and len(self.entries)<MAX_STEPS:
                self.entries.append(self.axis)
                self.samples+=len(self.axis['requests'])
            else:
                self.omitted+=1
            return out
        finally:
            self.axis=None

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is None:
            return batch
        data,planned=self.frame
        n=scheduler_output.total_num_scheduled_tokens
        spans=local_spans(data,planned,n)
        slots=[data['request_to_state_slot'][s.sequence] for s in spans]
        require(sum(s.stop-s.start for s in spans)==n and len(set(slots))==len(spans)
                and all(type(s) is int and 0<=s<self.ops.identity['runtime']['capacity'] for s in slots),
                'CACHE_FRAME')
        self.axis=dict(slots=slots,requests=[_id(s.sequence) for s in spans],
                       counts=[s.stop-s.start for s in spans],decode=[])
        return batch

    def report(self):
        return dict(super().report(),replica_axis=dict(engine=self.ops.identity['replica']['engine'],
                    dummy=self.dummy,no_forward=self.empty,omitted=self.omitted,steps=list(self.entries)))


def _id(sequence):
    return hashlib.sha256(sequence.encode()).hexdigest()


def _edge(o,changed,read):
    return dict(request=_id(o.sequence),slot=o.request_slot,physical=o.cache_slot,
                position=o.position,changed=changed,read=read)


class ReplicaCache(_Frame,kv.QsaCache):
    def stage(self,caches,key,value,slots,source,writer):
        change=super().stage(caches,key,value,slots,source,writer)
        self.axis['writer']=writer
        return change

    def finish_step(self,out):
        change=self.active
        super().finish_step(out)
        for row in change.decoded:
            entry=_edge(row.owner,row.query in change.changed_queries,row.query in change.read_queries)
            stored=change.writes[row.owner.sequence]
            if stored.displaced:
                entry.update(seed=stored.anchor.row.slot(),destination=stored.displaced.row.slot())
            self.axis['decode'].append(entry)


class _Readback(gdn.Readback):
    def __init__(self,parent):
        super().__init__()
        self.parent=parent

    def prove(self,owners,old,produced,*,fresh,sample):
        before=self.last
        count,frame=super().prove(owners,old,produced,fresh=fresh,sample=sample)
        edges=self.parent.axis['decode']
        for o in owners:
            prev=before.get(o.sequence)
            hit=bool(prev and o.sequence not in fresh and o.follows(prev[0]))
            edges.append(_edge(o,o.sequence in self.last,hit))
        require(sum(x['read'] for x in edges)==count,'CACHE_ALIAS_READS')
        return count,frame


class ReplicaAlias(_Frame,gdn.Q4Alias):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.chain=_Readback(self)

    def detach(self):
        super().detach()
        self.chain.parent=None
