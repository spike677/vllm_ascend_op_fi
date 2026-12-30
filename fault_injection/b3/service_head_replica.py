"""Bind a standard gathered vocabulary head independently in each DP replica.

The service permit covers the world. Neither that roster nor the expert group
defines the physical gather. Local columns are ordered by the actual TP group.
"""
import os
import sys

import torch

from . import service_reduction_site as reduction
from . import service_vocabulary_site as vocabulary
from .environment import fingerprint
from .quant_squeeze_v2 import _hash, require
from .service_admission import deployment, identify, runner_api
from .service_catalogue import CONTRACTS, VOCAB_NAME, ORDER_NAME, NONFINITE_NAME, RANGE_NAME
from .service_local_roles import Inventory as LocalInventory, _key, _layout, _proof, MAX_STEPS, MAX_EDGES
from .service_matmul_head import Q4Range
from .service_nonfinite_head import Q4Nonfinite
from .service_profiles import Q4
from .service_qsa_replicas import local_group, runner_call, runner_signature
from .service_reduction import Q4Reduction
from .service_vocabulary import Q4Vocabulary
from .service_vocabulary_group import validate_group as validate_block
from .service_vocabulary_read import sample_rows

NAMES=(VOCAB_NAME,ORDER_NAME,NONFINITE_NAME,RANGE_NAME)


def _columns(record):
    """Compare corresponding copies across engines, not different columns."""
    p=dict(record['ownership']['partition'])
    for field in ('members','rank'):
        p.pop(field)
    d=dict(record['dispatch'])
    d.pop('group')
    d.pop('owner',None)
    w=dict(record['operands']['weight'])
    return p,d,w


def verify_sites(rows,owners,identities,name):
    owners.verify_identities(identities)
    require(name in NAMES and len(owners.tp)==2 and all(len(t)==2 for t in owners.tp)
            and len(rows)==len(owners.members),'HEAD_REPLICA_GROUPS')
    spec=CONTRACTS[name]
    adapter,original=_variants()[name]
    for i,(r,x) in enumerate(zip(rows,identities,strict=True)):
        d=r['dispatch']
        require(tuple(local_group(x))==owners.world and x['runtime']==identities[0]['runtime']
                and x['software']['sha256']==identities[0]['software']['sha256']
                and r['rank']==owners.members[i] and r['boot']==owners.boots[i]
                and (r['startup_version'] is None or type(r['startup_version']) is int
                     and r['startup_version']>=0)
                and r['site']==vocabulary.SITE and r['method']==original.__name__
                and r['binding_method']==adapter.__name__ and r['role']==spec.role.key
                and r['semantic']==dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode)
                and r['witness']==_proof(x,r) and r['replica']==r['operands']
                and d['consumer']==spec.role.reader('q4') and d['mode']=='STANDARD'
                and d['storage_format']==2 and d['gather']=='all_gather' and d['group']==x['tp'],
                'HEAD_REPLICA_SITE')
    by_rank={r['rank']:r for r in rows}
    for team in owners.tp:
        members=[by_rank[r] for r in team]
        if name==VOCAB_NAME:
            validate_block(members,team,spec)
        else:
            reduction.validate_group(members,team,spec)
    for left,right in zip(*owners.tp,strict=True):
        require(_columns(by_rank[left])==_columns(by_rank[right]),'HEAD_REPLICA_COLUMN')
    return fingerprint(dict(service=owners.service,groups=owners.tp,boots=owners.boots,
                            name=name,witnesses=[r['witness'] for r in rows]))


def _pins(r,obj,identity):
    from vllm.distributed.parallel_state import get_tp_group
    tp=get_tp_group()
    api=sys.modules['vllm_ascend.worker.v2.model_runner']
    processor=r.model.get_submodule('language_model.logits_processor')
    require(not api.lmhead_tp_enable() and r.batch_sharder is None and r.sampler is not None
            and r.model.get_submodule(vocabulary.SITE) is obj and processor.use_all_gather is True
            and obj.parallel_mode.name=='STANDARD' and not processor.logits_as_input
            and processor.scale==1.0 and processor.soft_cap is None
            and list(tp.ranks)==identity['tp'] and tp.ranks[tp.rank_in_group]==identity['rank']
            and len(tp.ranks)==obj.tp_size==2 and obj.bias is None,'HEAD_REPLICA_PATH')
    return (id(tp),tp.rank_in_group,tuple(tp.ranks),r.execute_model,r.prepare_inputs,
            r.sample,r.model_state.compute_sample_logits,
            r.sampler.sample,obj.quant_method.apply,processor._get_logits_normal,processor._get_logits,
            processor._gather_logits,processor._apply_head,_layout(obj.weight),id(obj.shard_indices),
            processor.head_dtype,obj.org_vocab_size,obj.num_embeddings_padded)


class Inventory(LocalInventory):
    """Startup only. A live lease reuses its pinned target even during rollback."""
    def __init__(self,runner,identity,*,single=False):
        if single:
            require('replica' not in identity and identity['profile']=='q4-tp2'
                    and identity['runtime']['dp']==1 and identity['ep'] is None
                    and identity['tp']==[0,1] and identity['rank'] in identity['tp'],
                    'HEAD_SINGLE_GROUP')
        else:
            local_group(identity)
        self.single=single
        require(len(identity['tp'])==2 and identify(runner) is Q4 and runner_api(runner)=='v2'
                and deployment(runner)==identity['runtime'],'HEAD_REPLICA_RUNNER')
        self.runner_evidence = {}
        self.signature = runner_signature(runner,evidence=self.runner_evidence)
        runner_call(runner,runner.sample,('hidden_states','input_batch'),'HEAD_SAMPLE_INTERFACE')
        runner_call(runner.sampler,runner.sampler.sample,
                    ('logits','expanded_idx_mapping','idx_mapping','idx_mapping_np','pos'),
                    'HEAD_SAMPLE_PARAMETERS')
        self.runner,self.identity=runner,identity
        self.boot=fingerprint(identity)
        self.records={}
        self.writers={}
        self.errors={}
        for name,(adapter,original) in _variants().items():
            try:
                rec,obj,cls=(vocabulary.candidate(runner,identity) if name==VOCAB_NAME else
                             reduction.candidate(runner,identity,name=name))
                require(cls is original,'HEAD_REPLICA_METHOD')
                upstream=rec.pop('upstream')
                # All four variants bind the same physical head and reader.
                self.runner_evidence.setdefault('measured',{}).update(upstream['measured'])
                self.runner_evidence['unverified']=sorted(set(self.runner_evidence.get('unverified',()))
                                                         |set(upstream.get('unverified',())))
                spec=CONTRACTS[name]
                current=Q4Reduction.version(obj.weight)
                if not hasattr(self,'version'):
                    self.version=current
                require(current==self.version,'HEAD_STARTUP_VERSION')
                if name!=VOCAB_NAME:
                    require(rec['operands']['weight'].pop('version')==self.version,'HEAD_VERSION')
                info=dict(rec,replica=rec['operands'],binding_method=adapter.__name__,startup_version=self.version,
                          rank=identity['rank'],boot=identity['boot'],
                          semantic=dict(name=name,version=spec.version,gain=spec.gain,mode=spec.mode))
                if single:
                    from .service_admission import location_identity
                    fields={k:v for k,v in info.items() if k!='witness'}
                    info['witness']=location_identity(identity,info['site'],info['method'],
                                                       info['ownership'],fields)
                else:
                    info['witness']=_proof(identity,info)
                pins=_pins(runner,obj,identity)
                processor=runner.model.get_submodule('language_model.logits_processor')
                self.writers[name]=((id(runner),'sample'),(id(processor),'_get_logits_normal'),
                                    (id(obj.quant_method),'apply'),(id(processor),'_gather_logits'),
                                    (id(runner.sampler),'sample'))
                self.records[name]=(info,obj,adapter,pins)
            except (ValueError,RuntimeError,LookupError,TypeError,AttributeError,OSError,ImportError) as exc:
                self.errors[name]=str(exc)[:150] or type(exc).__name__

    def target(self,name):
        require(name in self.records,self.errors.get(name,'HEAD_REPLICA_NAME'))
        info,obj,cls,pins=self.records[name]
        require(self.boot==fingerprint(self.identity) and deployment(self.runner)==self.identity['runtime']
                and Q4Reduction.version(obj.weight)==self.version and pins==_pins(self.runner,obj,self.identity),'HEAD_REPLICA_DRIFT')
        return info,obj,cls


class _Delivery:
    """Observe exactly one sample projection and the corresponding sampler read."""
    def __init__(self,runner,module,ops,spec,*,measure=False):
        require(type(ops) is Inventory and ops.runner is runner and not measure
                and ops.target(self.key_name)[1] is module,'HEAD_REPLICA_TARGET')
        super().__init__(runner,module,ops,spec,measure=False)
        self.entries=[]
        self.used=self.omitted=self.outside=self.deliveries=0
        self.delivery_requested=os.environ.get('DCAT_HEAD_DELIVERY_SAMPLE')=='1'
        self.check_peer=self.delivery_requested
        self.peer=self._packet=None
        self._logits=self._receipt=self._facts=None

    def collect(self,facts):
        # Record independent controls without modifying a legacy hit counter.
        result=super().collect(facts)
        if self.key_name==ORDER_NAME:
            self._facts={k:facts[k] for k in ('order_deltas','tree_deltas','baseline_deltas','output_deltas')}
        elif self.key_name==RANGE_NAME:
            self._facts={k:facts['received'][k] for k in
                         ('nonfinite','positive_inf','negative_inf','nan','zeros','finite_nonzero')}
        else:
            self._facts=dict(changed=facts['changed'])
        return result

    @property
    def axis(self):
        return self._receipt

    @property
    def inside(self):
        return self.frame is not None or self.pending is not None or self._logits is not None

    def attach(self):
        # Called only at applied, after every Worker acknowledged drained.
        super().attach()
        try:
            self._bind(self.runner.sampler,'sample',self.receive)
        except Exception:
            self.detach()
            raise

    def normal(self,base,hidden_states,lm_head,embedding_bias=None):
        if self.frame is None:
            # Projection outside sample (for example, prompt scoring) has no sample row.
            # Join its collective unchanged. A persistent owner cannot claim
            # isolation from this other reader, so fail the evidence closed.
            self.outside+=1
            self.first_failure=self.first_failure or 'HEAD_OUTSIDE_SAMPLE'
            return base(hidden_states,lm_head,embedding_bias)
        logits=super().normal(base,hidden_states,lm_head,embedding_bias)
        require(self._logits is None,'HEAD_DUPLICATE_PROJECTION')
        self._logits=logits
        return logits

    def gather(self,base,logits):
        # Acceptance only. Capture after each variant has selected its actual
        # operand. Observation failure must never skip or repeat a collective.
        if not self.check_peer or self.peer is not None or self.frame is None:
            return super().gather(base,logits)

        def observe(local):
            try:
                ids,valid=sample_rows(self.frame)
                if valid and (self.key_name!=RANGE_NAME or len(ids)==len(valid)):
                    p=self.partition
                    first=self.member*p['weight_rows']
                    n=min(p['weight_rows'],p['org_vocab_size']-first)
                    require(n>0 and local.dtype==torch.bfloat16 and
                            local.shape==(len(ids),p['weight_rows']),'HEAD_SAMPLE_SOURCE')
                    self._packet=dict(rank=self.ops.identity['rank'],boot=self.ops.identity['boot'],
                        members=list(self.members),op=self.key_name,step=self.deliveries+1,
                        operation=self.operation,
                        rows=list(valid[:2]),columns=[first,first+n],
                        sent=_hash(local[list(valid[:2]),:n]))
            except Exception:
                self._packet=None
            return base(local)
        return super().gather(observe,logits)

    def receive(self,base,logits,expanded,mapping,indices,positions,*args,**kwargs):
        from .quant import same
        batch=self.frame
        require(batch is not None and self._receipt is None and same(logits,self._logits)
                and same(expanded,batch.expanded_idx_mapping) and same(mapping,batch.idx_mapping)
                and indices is batch.idx_mapping_np and not batch.num_draft_tokens
                and torch.equal(positions,batch.positions[batch.logits_indices]),'HEAD_SAMPLE_READER')
        ids,valid=sample_rows(batch)
        slots=indices.tolist()
        require(len(set(slots))==len(ids)==len(slots)==len(logits) and
                all(type(i) is int and 0<=i<self.ops.identity['runtime']['capacity'] for i in slots)
                and slots==expanded.tolist()==mapping.tolist(),'HEAD_SAMPLE_SLOTS')
        selected=() if self.key_name==RANGE_NAME and len(ids)!=len(valid) else valid
        if selected and self.key_name==VOCAB_NAME:
            block=logits.index_select(1,torch.tensor(self.persistent.eligible,device=logits.device))[list(selected)]
            require(bool(torch.isfinite(block).all()) and torch.equal(block,block[:,:1].expand_as(block)),
                    'HEAD_SAMPLE_COLLISION')
        if selected and self.key_name==NONFINITE_NAME:
            cols=[i*self.partition['weight_rows'] for i in range(len(self.members))]
            require(bool(torch.isposinf(logits[:,cols][list(selected)]).all()),'HEAD_SAMPLE_SENTINEL')
        if self._packet is not None:
            p=self.partition
            size=p['weight_rows']
            rows=list(selected[:2])
            try:
                require(rows==self._packet['rows'] and logits.dtype==torch.bfloat16 and
                        logits.shape[1]==p['org_vocab_size'],'HEAD_SAMPLE_PEER_AXIS')
                self._packet['received']=[_hash(logits[rows,i*size:(i+1)*size])
                                          for i in range(len(self.members))]
            except Exception:
                # Keep native sampling intact. The offline verifier will report
                # the missing first delivery instead of using another invocation.
                self._packet=None
        result=base(logits,expanded,mapping,indices,positions,*args,**kwargs)
        self._receipt=dict(requests=[_key(s) for s in ids],slots=slots,positions=positions.tolist(),
                           scheduled=[int(v) for v in batch.num_scheduled_tokens],facts=self._facts,
                           done=[int(v) for v in batch.num_computed_prefill_tokens_np],
                           lengths=[int(v) for v in batch.prefill_len_np],
                           valid=list(valid),selected=list(selected))
        return result

    def sample(self,base,hidden_states,input_batch,*args,**kwargs):
        before=self.steps
        try:
            out=super().sample(base,hidden_states,input_batch,*args,**kwargs)
            require(self.steps==before+1 and self._receipt is not None,'HEAD_MISSING_READER')
            n=len(self._receipt['requests'])
            self.deliveries+=1
            if len(self.entries)<MAX_STEPS and self.used+n<=MAX_EDGES:
                self.entries.append(self._receipt)
                self.used+=n
                if self._packet is not None and 'received' in self._packet:
                    self._packet['axis']=fingerprint({k:self._receipt[k] for k in
                                                      ('requests','positions','slots','selected')})
                    self.peer=self._packet
                if self._receipt['selected']:
                    self.check_peer=False
            else:
                self.omitted+=1
            return out
        except Exception as exc:
            self.first_failure=self.first_failure or str(exc)[:140]
            raise
        finally:
            self._logits=self._receipt=self._facts=self._packet=None
            if len(self.entries)>=MAX_STEPS or self.used>=MAX_EDGES or self.omitted:
                self.check_peer=False

    def report(self):
        axis=dict(engine=0 if getattr(self.ops,'single',False) else self.ops.identity['replica']['engine'],
                  outside=self.outside,
                  sampled=self.deliveries,omitted=self.omitted,steps=list(self.entries))
        if self.delivery_requested:
            axis['delivery_requested']=True
        if self.peer is not None:
            axis['delivery_sample']=self.peer
        return dict(super().report(),replica_axis=axis)


class _Lease:
    """Only journal one owned copy and one byte-verified restore, never an unrelated mutation."""
    def __init__(self,inventory,patch):
        self.inventory=inventory
        self.patch=patch
        self.before=inventory.version

    def __getattr__(self,key):
        return getattr(self.patch,key)

    def restore(self):
        pre=Q4Reduction.version(self.patch.original)
        count=len(self.patch.changes)
        self.patch.restore()
        current=Q4Reduction.version(self.patch.original)
        require(len(self.patch.restored)==count<=int(self.patch.owner) and
                ((self.before is None and pre is None and current is None) or
                 (self.before is not None and pre==self.before+count and current==pre+count)),
                'HEAD_UNACCOUNTED_WRITE')
        self.inventory.version=current


class _Transient(_Delivery):
    @classmethod
    def operands(cls,head):
        # A restored block advances the local Tensor version without changing
        # its contents. Inventory checks the version at every admission.
        # TransientHead.bound separately checks it throughout the live lease.
        value=super().operands(head)
        value['weight'].pop('version')
        return value


class PairedVocabulary(_Delivery,Q4Vocabulary):
    key_name=VOCAB_NAME

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.persistent=_Lease(self.ops,self.persistent)

    def bound(self):
        if not super().bound():
            return False
        actual=Q4Reduction.version(self.module.weight)
        expected=self.ops.version
        return (actual is None if expected is None else actual==expected+len(self.persistent.changes))


class PairedOrder(_Transient,Q4Reduction):
    key_name=ORDER_NAME


class PairedInf(_Transient,Q4Nonfinite):
    key_name=NONFINITE_NAME


class PairedRange(_Transient,Q4Range):
    key_name=RANGE_NAME


def _variants():
    return {VOCAB_NAME:(PairedVocabulary,Q4Vocabulary),ORDER_NAME:(PairedOrder,Q4Reduction),
            NONFINITE_NAME:(PairedInf,Q4Nonfinite),RANGE_NAME:(PairedRange,Q4Range)}
