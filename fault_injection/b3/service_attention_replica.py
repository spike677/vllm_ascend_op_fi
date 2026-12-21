"""Per-boot Qwen4 attention readers under a single paired service grant.

TP owns the head coordinates. DP owns independent request streams. Neither
the expert group nor the world roster determines local attention geometry.
"""
import sys
from collections import Counter, defaultdict
from functools import partial

import torch

from . import service_destination_site as destination, service_replay_site as replay
from .environment import fingerprint
from .quant_squeeze_v2 import require
from .service_admission import deployment, identify, runner_api
from .service_catalogue import CONTRACTS, DESTINATION_NAME, MASS_NAME
from .service_destination import Q4Destination
from .service_destination_group import validate_group as validate_destination
from .service_destination_read import ResidualRead
from .service_local_roles import Inventory as LocalInventory, _proof, _DecoderSession
from . import service_layer_roles as roles
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .service_replay import Q4Replay
from .service_replay_step import ReplayStep
from .service_text import COMMON, _call
from .service_qsa_input import OWNER, QSA

NAMES=(DESTINATION_NAME,MASS_NAME)


def sources(name):
    if name==DESTINATION_NAME:
        return {**COMMON,**destination.Q_RESIDUAL,
                **{k:replay.QB[k] for k in (replay.GBSA,replay.DISPATCH)}}
    require(name==MASS_NAME,'PAIRED_ATTENTION_NAME')
    return {**COMMON,**replay.QB}


def verify_sites(rows,owners,identities,name):
    owners.verify_identities(identities)
    require(name in NAMES and len(owners.tp)==2 and len(owners.tp[0]) in (1,2)
            and len(rows)==len(owners.members),'PAIRED_ATTENTION_WORLD')
    spec=CONTRACTS[name]
    _,adapter,original,validate=_variants()[name]
    grouped={}
    required=sorted({*sources(name),QSA})
    for i,(rec,x) in enumerate(zip(rows,identities,strict=True)):
        d=rec['dispatch']
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and rec['rank']==owners.members[i] and rec['boot']==owners.boots[i]
                and rec['binding_method']==adapter.__name__
                and rec['method']==original.__name__ and rec['role']==spec.role.key
                and rec['semantic']==dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode)
                and rec['witness']==_proof(x,rec) and rec['replica']==rec['operands']
                and d['model']=='q4' and d['group']==x['tp']
                and d['sources']==required,'PAIRED_ATTENTION_MEMBER')
        points=roles.unpack_points(rec,spec.role,x['runtime']['text_type'])
        require(all(s['dispatch']['sources']==required and s['dispatch']['group']==x['tp']
                    and s['dispatch']['model']=='q4' for s in points),'PAIRED_ATTENTION_SOURCES')
        grouped[rec['rank']]=points
    for team in owners.tp:
        for sites in zip(*(grouped[r] for r in team),strict=True):
            validate(sites,team,spec)
    for left,right in zip(*owners.tp,strict=True):
        for a,b in zip(grouped[left],grouped[right],strict=True):
            require(a['operands']==b['operands'] and dict(a['ownership'],rank=None)==
                    dict(b['ownership'],rank=None) and dict(a['dispatch'],group=None)==
                    dict(b['dispatch'],group=None),'PAIRED_ATTENTION_COLUMN')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[r['witness'] for r in rows]))


def _pins(r,m,name,identity,site):
    from vllm.distributed.parallel_state import get_tp_group
    tp=get_tp_group()
    _,layer,impl,reader=destination.owners(r,True,site)
    require(layer.self_attn is m and not layer.use_hc_sequence_parallel and m.attn_output_gate
            and list(tp.ranks)==identity['tp'] and tp.ranks[tp.rank_in_group]==identity['rank']
            and r.batch_sharder is None,'PAIRED_ATTENTION_PATH')
    orig=_variants()[name][2]
    common=(id(tp),tuple(tp.ranks),tp.rank_in_group,r.execute_model,r.prepare_inputs,
            layer.forward,m.forward,impl.forward,impl._dispatch_qsa,orig.operands(m),
            m.num_kv_heads,m.use_fused_qk_norm_rope_gate)
    if name==DESTINATION_NAME:
        return common+(layer.attn_hyper_connection.combine_and_mix,reader.combine_and_mix,reader.combine,
                      *(getattr(sys.modules[destination.HC],k) for k in destination.COMBINE))
    require(not m.indexer.skip_topk and m.indexer.compress_ratio==4,'PAIRED_MASS_INDEXER')
    return common+(m.o_proj.forward,sys.modules[replay.GBSA].generic_block_sparse_attention,
                   sys.modules[replay.NATIVE].generic_block_sparse_attention)


class Inventory(LocalInventory):
    layered=NAMES

    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and
                deployment(runner)==identity['runtime'],'PAIRED_ATTENTION_RUNNER')
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.layers,self.kinds=roles.text_axis(runner,'q4')
        self.review=roles.axis_review('q4',identity['runtime']['text_type'],self.kinds)
        aliases=defaultdict(list)
        for path,obj in runner.model.named_modules(remove_duplicate=False):
            aliases[id(obj)].append(path)
        self.provenance={}
        self.records={}
        self.writers={}
        self.errors={}
        for name,(select,adapter,original,_) in _variants().items():
            try:
                spec=CONTRACTS[name]
                paths=roles.paths('q4',spec.role,self.kinds)
                evidence={}
                records=[]
                targets=[]
                owners=set()
                slots=[(id(runner),'execute_model'),(id(runner),'prepare_inputs')]
                if name==DESTINATION_NAME:
                    slots.extend((id(sys.modules[destination.HC]),k) for k in destination.COMBINE)
                else:
                    slots.extend((id(sys.modules[k]),'generic_block_sparse_attention')
                                 for k in (replay.GBSA,replay.NATIVE))
                for path in paths:
                    point,obj,cls=select(runner,identity,spec,site=path,evidence=evidence,aliases=aliases)
                    require(cls is original and point['site']==path,'PAIRED_ATTENTION_METHOD')
                    _,layer,impl,reader=destination.owners(runner,True,path)
                    _call(impl._dispatch_qsa,'layer','query','kv_cache','attn_metadata','output',
                          'token_to_req','logical_positions','seq_lens')
                    targets_here=(obj,impl,layer.attn_hyper_connection,reader) if name==DESTINATION_NAME else (
                        obj,impl,obj.o_proj)
                    for target in targets_here:
                        require(id(target) not in owners and len(aliases.get(id(target),()))<=1,
                                'PAIRED_ATTENTION_ALIAS')
                        owners.add(id(target))
                    enter=layer.attn_hyper_connection if name==DESTINATION_NAME else obj
                    close=reader if name==DESTINATION_NAME else obj.o_proj
                    method='combine_and_mix' if name==DESTINATION_NAME else 'forward'
                    slots.extend(((id(enter),method),(id(impl),'_dispatch_qsa'),(id(close),method)))
                    records.append(point)
                    targets.append(obj)
                self.provenance[name]=dict(
                    measured={**self.runner_evidence.get('measured',{}),**evidence.get('measured',{})},
                    unverified=sorted(set(self.runner_evidence.get('unverified',()))
                                      |set(evidence.get('unverified',()))))
                record=roles.pack_points(records,self.kinds,self.review)
                module=tuple(targets)
                info=dict(record,replica=record['operands'],binding_method=adapter.__name__,rank=identity['rank'],boot=identity['boot'],
                          semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
                info['witness']=_proof(identity,info)
                pins=tuple(_pins(runner,m,name,identity,p) for p,m in zip(paths,module,strict=True))
                self.writers[name]=tuple(dict.fromkeys(slots))
                self.records[name]=(info,module,adapter,pins)
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
                self.errors[name]=str(exc)[:150] or type(exc).__name__

    def target(self,name):
        require(name in self.records,self.errors.get(name,'PAIRED_ATTENTION_SITE'))
        record,module,adapter,pins=self.records[name]
        require(fingerprint(self.identity)==self.boot and deployment(self.runner)==self.identity['runtime']
                and self.owns(name,module)
                and pins==tuple(_pins(self.runner,m,name,self.identity,p) for p,m in
                                zip(record['dispatch']['paths'],module,strict=True)),
                'PAIRED_ATTENTION_DRIFT')
        return record,module,adapter


class _Extent:
    def frame(self,n):
        spans,physical=self.live.prepared_rows
        # Publication is a logical prefix, HC and the gate read the full
        # initialized allocation after the producer has filled the prefix.
        pending=self.live.pending
        reading=pending is not None and 'source' in pending
        require(n==(physical if reading else spans[-1].stop),'D032_ATTENTION_SPANS')
        return self.frame_info(spans)

    def physical_rows(self,info):
        extent=self.live.axis['extent']
        require(info[1]==extent['valid'],'PAIRED_ATTENTION_EXTENT')
        return extent['physical']


class _DestinationRead(_Extent,ResidualRead):
    def save(self,out,info,producer):
        super().save(out,info,producer)
        self.live.axis['producer']=producer

    def record_read(self,info,n,output,metrics,source):
        axis=self.live.axis
        route=self.actual
        require('receipt' not in axis and route in self.routes,'DESTINATION_REPEAT')
        super().record_read(info,n,output,metrics,source)
        axis['receipt']=dict(metrics,reader=route,valid=info[1],physical=n)

    def combine(self,base,*args,**kw):
        if self.expected is not None and self.in_step():
            self.actual=base.__name__
        return super().combine(base,*args,**kw)


class ReplicaDestination(Q4Destination):
    def __init__(self,runner,module,inventory,spec,*,site):
        super().__init__(runner,module,inventory,spec,site=site)
        self.path=_DestinationRead(self)

    def attention(self,base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                  logical_positions,seq_lens):
        result=super().attention(base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                                 logical_positions,seq_lens)
        if self.path.in_step() and self.pending is not None and 'source' in self.pending:
            from .service_qsa_pages import integers
            spans=self.pending['info'][0]
            lengths=integers(seq_lens[:len(spans)])
            self.axis['first']=[length-(s.stop-s.start) for length,s in zip(lengths,spans,strict=True)]
        return result


class _ReplayStep(_Extent,ReplayStep):
    def begin(self,query,positions,table,*,window=None):
        super().begin(query,positions,table,window=window)
        self.live.axis['first']=[positions[s.start] for s in self.scope['info'][0]]

    def commit(self,out):
        s=self.scope
        result=super().commit(out)
        axis=self.live.axis
        require('parts' not in axis,'MASS_DUPLICATE_STEP')
        axis['parts']=[s['parts'][row] for row in sorted(s['parts'])]
        if not s['outputs']:
            axis['receipt']=dict(valid=len(out),physical=self.physical_rows(s['info']),changed=0,changed_rows=0,reader=None,projected=False)
        return result

    def consumed(self,reader,output):
        super().consumed(reader,output)
        self.actual=reader

    def record_read(self,info,n,output,metrics,source):
        axis=self.live.axis
        require('receipt' not in axis and self.physical_rows(info)==n,'MASS_DUPLICATE_READER')
        super().record_read(info,n,output,metrics,source)
        axis['receipt']=dict(valid=info[1],physical=n,reader=self.actual,projected=False,**metrics)


class ReplicaReplay(Q4Replay):
    def __init__(self,runner,module,inventory,spec):
        super().__init__(runner,module,inventory,spec)
        self.path=_ReplayStep(self)

    def attention(self,base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                  logical_positions,seq_lens):
        result=super().attention(base,layer,query,kv_cache,attn_metadata,output,token_to_req,
                                 logical_positions,seq_lens)
        p=self.pending
        if not self.path.in_step() or self.path.refused or p is None:
            return result
        try:
            n=p['info'][1]
            rows=self.path.physical_rows(p['info'])
            require(len(output)==rows and output.is_contiguous() and output.dtype==torch.bfloat16
                    and output.shape[1:]==p['source'].shape[1:],'MASS_PHYSICAL')
            if rows!=n:
                # The dispatch publishes only live rows. The gate reads the entire
                # allocation, including the zero tail initialized by QSA.
                require(not output[n:].count_nonzero().item(),'MASS_PADDING_SOURCE')
                shadow=output.clone()
                shadow[:n].copy_(p['private'])
                require(torch.equal(output[n:].view(torch.int16),shadow[n:].view(torch.int16)),
                        'MASS_PADDING_WRITE')
                p.update(source=output,private=shadow)
        except Exception as exc:
            self.path.reject(exc)
        return result

    def project(self,base,x,*args,**kwargs):
        pending=self.pending is not None and self.path.in_step()
        result=super().project(base,x,*args,**kwargs)
        if pending and not self.path.refused:
            self.axis['receipt']['projected']=True
        return result


class _AttentionLayers(_DecoderSession):
    inventory_type=Inventory

    def prepare(self,base,scheduler_output,*args,**kwargs):
        batch=super().prepare(base,scheduler_output,*args,**kwargs)
        if self.frame is not None:
            n=batch.num_tokens
            physical=self.axis.pop('physical')
            self.axis['extent']=dict(valid=n,physical=physical,padding=physical-n)
            for p in self.points:
                p.axis['extent']=self.axis['extent']
                if self.name==MASS_NAME:
                    p.path.reset()
                else:
                    p.path.finished=False
        return batch

    def _complete(self,p):
        data=p.axis
        if (p.pending is not None or 'receipt' not in data or 'first' not in data
                or data['first']!=self.axis.setdefault('first',data['first'])):
            self.first_failure=self.first_failure or p.first_failure or 'PAIRED_ATTENTION_SEQUENCE'
        else:
            field='producer' if self.name==DESTINATION_NAME else 'parts'
            if len(self.paths)==1:
                self.axis[field]=data[field]
            else:
                data['receipt'][field]=data[field]
        self._finish(p)

    def _dispatch(self,p,base,*args,**kwargs):
        if self.current is p:
            return p.attention(base,*args,**kwargs)
        if p.path.in_step():
            self.first_failure=self.first_failure or 'PAIRED_ATTENTION_OWNER'
        return base(*args,**kwargs)

    def report(self):
        out=super().report()
        for attr,field in [('routes','deliveries'),('produced','producers')]:
            if attr=='produced' and self.name!=MASS_NAME:
                continue
            out[field]=dict(sum((getattr(p.path,attr) for p in self.points),Counter()))
            for row,p in zip(out.get('points',()),self.points):
                row[field]=dict(getattr(p.path,attr))
                row['skipped']=dict(p.stats.skipped)
        return out


class DestinationLayers(_AttentionLayers):
    factory=ReplicaDestination
    name=DESTINATION_NAME

    def _point(self,i,obj):
        return self.factory(self.runner,obj,self.inventory,self.spec,site=self.paths[i])

    def _readers(self):
        for key in destination.COMBINE:
            self._bind(sys.modules[destination.HC],key,self._combine)
        for i,p in enumerate(self.points):
            self._bind(p.layer.attn_hyper_connection,'combine_and_mix',partial(self._enter,i))
            self._bind(p.impl,'_dispatch_qsa',partial(self._dispatch,p))
            self._bind(p.reader,'combine_and_mix',partial(self._close,p))

    def _enter(self,i,base,*args,**kwargs):
        if not self._begin(i):
            return base(*args,**kwargs)
        return self.current.path.start(base,*args,**kwargs)

    def _close(self,p,base,*args,**kwargs):
        if self.current is not p or not p.path.in_step():
            return base(*args,**kwargs)
        try:
            return p.path.reader(base,*args,**kwargs)
        finally:
            self._complete(p)

    def _combine(self,base,*args,**kwargs):
        p=self.current
        if p is not None and p.path.in_step():
            return p.path.combine(base,*args,**kwargs)
        return base(*args,**kwargs)


class ReplayLayers(_AttentionLayers):
    factory=ReplicaReplay
    name=MASS_NAME

    def _point(self,i,obj):
        return self.factory(self.runner,obj,self.inventory,self.spec)

    def _readers(self):
        for key in (replay.GBSA,replay.NATIVE):
            self._bind(sys.modules[key],'generic_block_sparse_attention',self._gbsa)
        for i,p in enumerate(self.points):
            self._bind(p.module,'forward',partial(self._forward,i))
            self._bind(p.impl,'_dispatch_qsa',partial(self._dispatch,p))
            self._bind(p.projection,'forward',partial(self._projection,p))

    def _forward(self,i,base,*args,**kwargs):
        if not self._begin(i):
            return base(*args,**kwargs)
        p=self.current
        try:
            return p.forward(base,*args,**kwargs)
        finally:
            if p.pending is not None or p.path.scope is not None:
                p.path.reject(ValueError('MASS_INCOMPLETE'))
            self._complete(p)

    def _gbsa(self,base,*args,**kwargs):
        p=self.current
        if p is not None and p.path.in_step():
            return p.gbsa(base,*args,**kwargs)
        return base(*args,**kwargs)

    def _projection(self,p,base,*args,**kwargs):
        if self.current is p and p.path.in_step():
            return p.project(base,*args,**kwargs)
        return base(*args,**kwargs)


def _variants():
    return {DESTINATION_NAME:(destination.candidate,DestinationLayers,Q4Destination,validate_destination),
            MASS_NAME:(replay.candidate,ReplayLayers,Q4Replay,replay.validate_group)}
