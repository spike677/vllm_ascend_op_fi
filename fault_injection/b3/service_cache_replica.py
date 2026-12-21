"""Local QSA main pages and GDN recurrent state under one service-wide DP2 grant."""
from collections import Counter
import hashlib
import threading
import sys
from pathlib import PurePosixPath

from . import service_layer_roles as roles
from .service_qsa_pages import distinct_pools
from . import service_gdn as gdn, service_qsa_cache as kv, service_text as text
from .environment import fingerprint
from .service_admission import deployment, identify, location_identity, permit, runner_api
from .service_catalogue import CONTRACTS, ALIAS, ALIAS_NAME, MAIN_CACHE, ADDRESS_NAME
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .quant_squeeze_join import local_spans
from .quant_squeeze_v2 import require, SqueezeV2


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
    layered=not alias and 'paths' in ref
    method='ReplicaAlias' if alias else 'CacheSession' if layered else 'ReplicaCache'
    site=_site(role)
    require(ref['name']==name and ref['mode']==spec.mode and ref['gain']==spec.gain and
            ref['version']==spec.version and ref['reader']==role.reader('q4'),'CACHE_ROLE')
    if alias:
        require(ref['sources']==gdn.SOURCES and ref['native']['sha256']==gdn.LAUNCHER and
                PurePosixPath(ref['native']['path']).is_absolute() and
                PurePosixPath(ref['native']['path']).name=='libfla_npu_stable.so' and
                ref['core']==dict(layer=gdn.BASE+'.QwenGatedDeltaNetAttention',patch=gdn.PATCH,
                                 core=gdn.GDN+'.AscendGatedDeltaNetAttention._forward_core'),'CACHE_GDN_PROVIDER')
    elif layered:
        paths=roles.paths('q4',role,ref['axis'])
        require(paths and ref['paths']==list(paths) and ref['manifest']==roles.rules()[0]
                and len(ref['points'])==len(paths),'CACHE_SCOPE')
        site=roles.display('q4',paths)
        for path,point in zip(paths,ref['points'],strict=True):
            require(point['owner']==path and point['interface']==kv.CACHE_INTERFACE and
                    point['compress_ratio']==4 and point['page_size']==128 and
                    point['consumer']==role.reader('q4') and
                    point['writers']==['independent','lightning_v2'] and
                    all(type(point[k]) is bool for k in ('hot','parent_fused','fuse_indexer')),
                    'CACHE_QSA_PROVIDER')
    else:
        # The historical checker can replay old receipts, but the new Worker
        # issues only a complete, manifest-bound witness for main pages.
        require(ref['qsa'] in text.PATHS and ref['sources']==text.COMMON and
                ref['cache_sources']==kv.SOURCES and ref['compress_ratio']==4 and
                ref['page_size']==128 and ref['consumer']==role.reader('q4') and
                ref['writers']==['independent','lightning_v2'] and
                all(type(ref[k]) is bool for k in ('hot','parent_fused','fuse_indexer')),'CACHE_QSA_PROVIDER')
    for i,(r,x) in enumerate(zip(rows,identities,strict=True)):
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and r['boot']==owners.boots[i] and r['rank']==owners.members[i] and r['dispatch']==ref
                and r['role']==role.key and r['site']==site and r['method']==method,'CACHE_REPLICA_SITE')
        # Different engines can have different local pool sizes. They must own
        # the same partition of heads/columns at the same TP coordinate.
        if layered:
            views=[r['replica']] if len(paths)==1 else r['replica']['by_site']
            require(len(views)==len(paths),'CACHE_LAYERS')
            partition=_heads(views[0],width,i%width,ref)
            require(all(_heads(v,width,i%width,ref)==partition for v in views),'CACHE_HEAD_DRIFT')
        else:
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
                  owner.fuse_indexer_projection,owner.indexer.compress_ratio,owner.indexer.skip_topk,
                  owner.layer_name,owner.indexer.raw_key_cache.prefix,
                  sys.modules[kv.STORE].pack_qsa_group_indices_npu,
                  sys.modules[kv.NATIVE].generic_block_sparse_attention)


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
        self.layer_evidence={}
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
            self._bind_main()
            return
        refs=tuple(owner.kv_cache[:2])
        self.records[role]=(owner,refs,_pool(refs),_members(r,owner,role),facts,adapter)

    def _bind_main(self):
        r,x=self.runner,self.identity
        self.layers,self.kinds=roles.text_axis(r,'q4')
        paths=roles.paths('q4',MAIN_CACHE,self.kinds)
        require(paths,'CACHE_NO_LAYERS')
        self.layer_evidence=dict(measured=dict(self.runner_evidence.get('measured',{})),
                                 unverified=list(self.runner_evidence.get('unverified',())))
        points=[]
        for path in paths:
            facts,owner,fn=kv.cache_candidate(r,x,MAIN_CACHE,site=path,evidence=self.layer_evidence)
            require(fn is kv.QsaCache and facts['site']==path,'CACHE_QSA_BINDING')
            refs=tuple(owner.kv_cache)
            points.append((owner,refs,_pool(refs),_members(r,owner,MAIN_CACHE),facts))
        require(len({id(p[0]) for p in points})==len(points),'CACHE_OWNER_ALIAS')
        distinct_pools(p[1] for p in points)
        self.main=tuple(points)
        self.main_paths=paths
        owners=tuple(p[0] for p in points)
        self.target_main=owners if len(owners)>1 else owners[0]
        ownership=points[0][-1]['ownership']
        require(all(p[-1]['ownership']==ownership for p in points),'CACHE_HEAD_DRIFT')
        cfg=r.vllm_config.model_config.hf_text_config
        plan=dict(heads=cfg.num_attention_heads,kv_heads=cfg.num_key_value_heads,
                  paths=list(paths),axis=list(self.kinds),manifest=roles.rules()[0],
                  points=[p[-1]['dispatch'] for p in points])
        self.records[MAIN_CACHE]=dict(dispatch=plan,site=roles.display('q4',paths),
            ownership=ownership,replica=CacheSession.operands(self.target_main),role=MAIN_CACHE.key)

    def owns(self,target):
        cfg=self.runner.vllm_config.model_config.hf_text_config
        model=self.runner.model
        if (target is not self.target_main or tuple(cfg.layer_types)!=self.kinds or
                cfg.num_hidden_layers!=len(self.kinds) or
                model.get_submodule(roles.rules()[1]['q4']['root']) is not self.layers):
            return False
        for path,(owner,refs,pool,_,_) in zip(self.main_paths,self.main,strict=True):
            if not (model.get_submodule(path) is owner and owner.layer_name==path+'.attn' and
                    len(owner.kv_cache)==2 and all(a is b for a,b in zip(owner.kv_cache,refs,strict=True))
                    and _pool(refs)==pool):
                return False
        return True

    def current(self,role):
        require(role in self.records,self.errors.get(role,'CACHE_UNBOUND'))
        r,x=self.runner,self.identity
        require(self.boot==fingerprint(x) and r.batch_sharder is None and deployment(r)==x['runtime'],
                'CACHE_BINDING_DRIFT')
        if role==MAIN_CACHE:
            facts=self.records[role]
            require(self.owns(self.target_main),'CACHE_BINDING_DRIFT')
            _,hot=text.capability_state(sys.modules[text.QSA],sys.modules[text.CAPS],sys.modules[text.DEVICE])
            for obj,_,_,funcs,row in self.main:
                require(_members(r,obj,role)==funcs and text.q4_heads(r,obj,x)==facts['ownership']
                        and hot is row['dispatch']['hot'] and obj.use_fused_qk_norm_rope_gate is
                        row['dispatch']['parent_fused'],'CACHE_QSA_CHANGED')
            return self.target_main,facts,CacheSession
        obj,refs,pool,funcs,facts,adapter=self.records[role]
        require(r.model.get_submodule(_site(role)) is obj and _members(r,obj,role)==funcs
                and all(a is b for a,b in zip(obj.kv_cache[:2],refs,strict=True)) and _pool(refs)==pool
                and adapter.operands(obj)==facts['replica'],'CACHE_BINDING_DRIFT')
        gdn.layout(*refs)
        require(obj.tp_size==len(x['tp']) and [obj.key_dim,obj.key_dim,obj.value_dim]==
                facts['dispatch']['global_columns'],'CACHE_ALIAS_CHANGED')
        return obj,facts,adapter

    def target(self,name):
        require(name in NAMES,'CACHE_SCOPE')
        spec=CONTRACTS[name]
        module,base,adapter=self.current(spec.role)
        facts=dict(base,upstream=self.layer_evidence if spec.role==MAIN_CACHE else self.runner_evidence,
                   rank=self.identity['rank'],boot=self.identity['boot'],method=adapter.__name__,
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
        if spec.role==MAIN_CACHE:
            self._init_schedule(runner,module,inventory,spec,measure)
        else:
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


class ReplicaCache(kv.QsaCache):
    """One owner's history. The parent session holds the only global hooks."""
    def bound(self):
        return (self.runner.model.get_submodule(self.site) is self.module and
                self.module.layer_name==self.site+'.attn' and self.module.impl is self.impl and
                len(self.module.kv_cache)==2 and
                all(a is b for a,b in zip(self.module.kv_cache,self.caches,strict=True))
                and _pool(self.caches)==self.pool)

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


class CacheSession(_Frame,SqueezeV2):
    """A single scheduler frame, with separate histories and readback per physical owner."""
    def __init__(self,runner,module,inventory,spec,*,measure=False):
        super().__init__(runner,module,inventory,spec,measure=measure)
        self.current_point=None
        self.fresh=set()
        self.points=[]
        for site,(obj,_,pool,_,_) in zip(inventory.main_paths,inventory.main,strict=True):
            leaf=ReplicaCache(runner,obj,inventory,spec)
            leaf.site,leaf.pool=site,pool
            self.points.append(leaf)

    @staticmethod
    def operands(module):
        if isinstance(module,tuple):
            return dict(by_site=[kv.QsaCache.operands(x) for x in module])
        return kv.QsaCache.operands(module)

    @property
    def inside(self):
        return self.current_point is not None

    @property
    def tail_lease(self):
        return next((p.tail_lease for p in self.points if p.tail_lease is not None),None)

    def bound(self):
        return self.ops.owns(self.module) and all(p.bound() for p in self.points)

    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'QSA_CACHE_ATTACH')
        try:
            self._bind(self.runner,'execute_model',self.execute)
            self._bind(self.runner,'prepare_inputs',self.prepare)
            installed=set()
            for i,p in enumerate(self.points):
                self._bind(p.module,'_run_qsa',self._invoke(i))
                if id(p.impl) not in installed:
                    self._bind(p.impl,'do_kv_cache_update',self._route('independent',p.impl))
                    installed.add(id(p.impl))
            self._bind(self.points[0].li,'pack_qsa_group_indices_npu',self._route('packed'))
            self._bind(self.points[0].gbsa,'generic_block_sparse_attention',self._route('read'))
        except Exception:
            self.detach()
            raise

    def _route(self,method,impl=None):
        def call(base,*args,**kw):
            p=self.current_point
            if p is None or not p.owned():
                return base(*args,**kw)
            if impl is not None and p.impl is not impl:
                p.failed(ValueError('QSA_CACHE_OWNER'))
                return base(*args,**kw)
            return getattr(p,method)(base,*args,**kw)
        return call

    def detach(self):
        require(not self.inside and all(p.active is None and not p.inside and p.thread is None
                and p.frame is None for p in self.points),'QSA_CACHE_INFLIGHT')
        require(self.tail_lease is None,'QSA_TAIL_UNRESTORED')
        super().detach()
        for p in self.points:
            p.previous.clear()
        self.fresh.clear()

    def execute(self,base,scheduler_output,*args,**kw):
        def run(*args,**kwargs):
            if self.thread is None:
                return base(*args,**kwargs)
            self.seen=False
            self.next_owner=0
            self.fresh=set(scheduler_output.finished_req_ids)
            self.fresh.update(x.req_id for x in scheduler_output.scheduled_new_reqs)
            try:
                result=base(*args,**kwargs)
                self.seen=self.next_owner==len(self.points)
                if self.seen and self.prefill:
                    self.frame=None
                return result
            finally:
                self.fresh.clear()
                if not self.seen or self.first_failure:
                    for p in self.points:
                        p.previous.clear()
        self.prefill=None
        return super().execute(run,scheduler_output,*args,**kw)

    def _invoke(self,index):
        def call(base,*args,**kwargs):
            if self.thread!=threading.get_ident() or self.frame is None or self.first_failure:
                return base(*args,**kwargs)
            require(not self.inside,'QSA_NESTED_LAYER')
            if index!=self.next_owner:
                self.first_failure='QSA_CACHE_LAYER_ORDER'
                return base(*args,**kwargs)
            self.next_owner+=1
            p=self.points[index]
            p.axis=self.axis
            if len(self.points)>1:
                self.axis.pop('decode',None)
                p.axis=dict(site=p.site,decode=[])
                self.axis.setdefault('points',[]).append(p.axis)
            p.thread,p.frame,p.fresh,p.steps=self.thread,self.frame,self.fresh,self.steps
            p.seen=False
            self.current_point=p
            prior=p.stats.counts.copy()
            try:
                result=p.run(base,*args,**kwargs)
                prefill=p.frame is None
                if self.prefill is not None and self.prefill!=prefill:
                    p.failed(ValueError('QSA_LAYER_PREFILL'))
                self.prefill=prefill
                return result
            finally:
                self.first_failure=self.first_failure or p.first_failure
                self.stats.counts.update(p.stats.counts-prior)
                p.thread=p.frame=p.axis=None
                self.current_point=None
        return call

    def report(self):
        result=super().report()
        details=[]
        for p in self.points:
            details.append(dict(site=p.site,main_writes=dict(p.writers),gbsa=dict(p.consumers),
                cache=dict(p.totals),tracked=len(p.previous),readers=p.completed,
                attempts=dict(p.stats.counts),membership_sha256=p.trace.hexdigest(),
                first_failure=p.first_failure))
        result['skipped']=dict(sum((p.stats.skipped for p in self.points),Counter()))
        for key in ('main_writes','gbsa','cache','batches'):
            total=Counter()
            for p,d in zip(self.points,details,strict=True):
                total.update(p.batches if key=='batches' else d[key])
            result[key]=dict(total)
        if len(details)>1:
            result['points']=details
        return dict(result,role=self.spec.role.key,reader=self.spec.role.reader('q4'),
                    tracked=sum(d['tracked'] for d in details),readers=sum(p.completed for p in self.points),
                    membership_sha256=(details[0]['membership_sha256'] if len(details)==1 else
                                       fingerprint([d['membership_sha256'] for d in details])))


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
