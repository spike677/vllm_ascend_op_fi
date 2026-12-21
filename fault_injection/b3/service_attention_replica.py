"""Per-boot Qwen4 attention readers under a single paired service grant.

TP owns the head coordinates. DP owns independent request streams. Neither
the expert group nor the world roster determines local attention geometry.
"""
import sys

import torch

from . import service_destination_site as destination, service_replay_site as replay
from .environment import fingerprint
from .quant_squeeze_v2 import require
from .service_admission import deployment, identify, runner_api
from .service_catalogue import CONTRACTS, DESTINATION_NAME, MASS_NAME
from .service_destination import Q4Destination
from .service_destination_group import validate_group as validate_destination
from .service_destination_read import ResidualRead
from .service_local_roles import Inventory as LocalInventory, _proof
from .service_q4_row_extent import PrefixSchedule
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_signature
from .service_replay import Q4Replay
from .service_replay_step import ReplayStep
from .service_text import COMMON, OWNER, PATHS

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
    first=rows[0]
    for i,(rec,x) in enumerate(zip(rows,identities,strict=True)):
        d=rec['dispatch']
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and rec['rank']==owners.members[i] and rec['boot']==owners.boots[i]
                and rec['site']==OWNER and rec['binding_method']==adapter.__name__
                and rec['method']==original.__name__ and rec['role']==spec.role.key
                and rec['semantic']==dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode)
                and rec['witness']==_proof(x,rec) and rec['replica']==rec['operands']
                and d['model']=='q4' and d['group']==x['tp']
                and d['sources']==sources(name) and d['qsa'] in PATHS
                and dict(d,group=None)==dict(first['dispatch'],group=None),'PAIRED_ATTENTION_MEMBER')
    by_rank={r['rank']:r for r in rows}
    for team in owners.tp:
        validate([by_rank[r] for r in team],team,spec)
    for left,right in zip(*owners.tp,strict=True):
        a,b=by_rank[left],by_rank[right]
        require(a['operands']==b['operands'] and dict(a['ownership'],rank=None)==
                dict(b['ownership'],rank=None),'PAIRED_ATTENTION_COLUMN')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[r['witness'] for r in rows]))


def _pins(r,m,name,identity):
    from vllm.distributed.parallel_state import get_tp_group
    tp=get_tp_group()
    _,layer,impl,reader=destination.owners(r,True)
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
    def __init__(self,runner,identity):
        local_group(identity)
        require(identify(runner) is Q4 and runner_api(runner)=='v2' and
                deployment(runner)==identity['runtime'],'PAIRED_ATTENTION_RUNNER')
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.records={}
        self.errors={}
        for name,(select,adapter,original,_) in _variants().items():
            try:
                spec=CONTRACTS[name]
                record,module,cls=select(runner,identity,spec)
                require(cls is original and record['site']==OWNER,'PAIRED_ATTENTION_METHOD')
                info=dict(record,replica=record['operands'],binding_method=adapter.__name__,rank=identity['rank'],boot=identity['boot'],
                          semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
                info['witness']=_proof(identity,info)
                self.records[name]=(info,module,adapter,_pins(runner,module,name,identity))
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
                self.errors[name]=str(exc)[:150] or type(exc).__name__

    def target(self,name):
        require(name in self.records,self.errors.get(name,'PAIRED_ATTENTION_SITE'))
        record,module,adapter,pins=self.records[name]
        require(fingerprint(self.identity)==self.boot and deployment(self.runner)==self.identity['runtime']
                and pins==_pins(self.runner,module,name,self.identity),'PAIRED_ATTENTION_DRIFT')
        return record,module,adapter


class _Extent:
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


class ReplicaDestination(PrefixSchedule,Q4Destination):
    inventory_type=Inventory

    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,DESTINATION_NAME,measure)
        super().__init__(runner,module,inventory,spec)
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


class ReplicaReplay(PrefixSchedule,Q4Replay):
    inventory_type=Inventory

    def __init__(self,runner,module,inventory,spec,*,measure=False):
        self._start(runner,module,inventory,MASS_NAME,measure)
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


def _variants():
    return {DESTINATION_NAME:(destination.candidate,ReplicaDestination,Q4Destination,validate_destination),
            MASS_NAME:(replay.candidate,ReplicaReplay,Q4Replay,replay.validate_group)}
