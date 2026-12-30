"""Persistent segmented vocabulary collisions under the shared service lifecycle."""
import threading
import torch

from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_vocabulary_ops import VocabularyPatch
from .service_vocabulary_read import HeadRead, sample_rows
from .service_vocabulary_site import SITE, describe_local, tokens_for


class HeadProjection(SqueezeV2):
    def uses_batch(self):
        from .service_admission import runner_api
        return self.model == 'q4' or runner_api(self.runner) == 'v2'

    """Runner mapping and reader binding for the observed LM-head invocation."""
    def attach(self):
        require(not self.pins and not self.steps and self.bound(),'VOCAB_ATTACH')
        try:
            if self.uses_batch():
                self._bind(self.runner,'sample',self.sample)
            self._bind(self.processor,'_get_logits_normal',self.normal)
            self._bind(self.method,'apply',self.apply)
            if getattr(self.module,'tp_size',None) != 1:
                self._bind(self.processor,'_gather_logits',self.gather)
            # The live binding and its undo record exist before the first write.
            if self.persistent is not None:
                self.persistent.install(**({'streaming':True} if getattr(self,'streaming',False) else {}))
        except Exception:
            self.detach()
            raise

    def sample(self, base, hidden_states, input_batch, *args, **kwargs):
        require(self.frame is None,'VOCAB_SAMPLE_OVERLAP')
        self.frame=input_batch
        try:
            return base(hidden_states,input_batch,*args,**kwargs)
        finally:
            self.frame=None

    def mapping(self):
        if self.uses_batch():
            require(self.frame is not None and self.runner.batch_sharder is None,
                    'VOCAB_SAMPLE_CONTEXT')
            return sample_rows(self.frame)
        n=int(self.runner.num_discarded_requests)
        require(0<=n<=self.runner.input_batch.num_reqs,'VOCAB_DISCARD_COUNT')
        discard=tuple(map(int,self.runner.discard_request_indices.np[:n]))
        require(len(discard)==n,'VOCAB_DISCARD_INCOMPLETE')
        return sample_rows(self.runner.input_batch,discard=discard)

    def apply(self,base,layer,x,bias=None):
        if self.pending is None or layer is not self.module or self.thread!=threading.get_ident():
            return base(layer,x,bias=bias)
        with self.pending:
            local = base(layer,x,bias=bias)
        if getattr(layer,'tp_size',None) == 1:
            return self.pending.deliver(None,local)
        return local

    def gather(self,base,logits):
        if self.pending is None or self.thread!=threading.get_ident():
            return base(logits)
        return self.pending.gather(base,logits)


class VocabularyBinding(HeadProjection):
    """One owned parameter block per group, one observation per real projection."""
    def __init__(self, runner, module, ops, spec, *, measure=False):
        from vllm.distributed.parallel_state import get_tp_group
        self._init_schedule(runner,module,ops,spec,measure)
        self.processor=runner.model.get_submodule('language_model.logits_processor')
        self.group=get_tp_group()
        self.member=self.group.rank_in_group
        self.members=tuple(self.group.ranks)
        self.partition,plan=describe_local(module,self.members,self.member,tokens_for(module))
        self.method=module.quant_method
        self.rank=self.members[self.member]
        self.persistent=VocabularyPatch(module,plan,self.rank,spec)
        self.joined=0
        self.result_rows=0
        self.bound_owner=plan['owner']
        require(self.bound(),'VOCAB_BOUND')

    @staticmethod
    def operands(head):
        tokens=tokens_for(head)
        w=head.weight
        origin=head.shard_indices.org_vocab_start_index
        stop=head.shard_indices.org_vocab_end_index
        local=[t-origin for t in tokens if origin<=t<stop]
        require(len(local) in (0,len(tokens)),'VOCAB_BLOCK_SPANS_SHARDS')
        from .service_vocabulary_ops import row_digest
        return dict(weight=dict(shape=list(w.shape),dtype=str(w.dtype),
                                local_rows=local,sha256=row_digest(w,local) if local else None))

    def bound(self):
        from vllm.distributed.parallel_state import get_tp_group
        module=self.module
        current,_=describe_local(module,self.members,self.member,tokens_for(module))
        return (get_tp_group() is self.group and self.group.rank_in_group==self.member
                and tuple(self.group.ranks)==self.members and current==self.partition
                and self.runner.model.get_submodule(SITE) is module
                and module.quant_method is self.method and module.weight is self.persistent.original
                and self.runner.model.get_submodule('language_model.logits_processor') is self.processor)

    def normal(self,base,hidden_states,lm_head,embedding_bias=None):
        require(self.thread is None and self.pending is None and lm_head is self.module,
                'VOCAB_REENTRY_OR_TARGET')
        self.thread=threading.get_ident()
        self.steps+=1
        try:
            watch=self.pending=HeadRead(hidden_states,lm_head.weight)
            logits=base(hidden_states,lm_head,embedding_bias)
            require(self.bound() and embedding_bias is None,'VOCAB_TARGET_CHANGED')
            requests,indices=self.mapping()
            require(len(requests)==len(hidden_states),'VOCAB_PADDED_PROJECTION')
            key=str(len(indices))
            sample=self.measure and 0<len(indices)<=8 and key not in self.examples
            facts=watch.review(logits,self.persistent,valid=indices,sample=sample)
            self.joined+=1
            self.result_rows+=len(indices)
            self.padding+=len(requests)-len(indices)
            self.batches[key+'-single']+=1
            self.trace.update(repr((requests,indices)).encode())
            self.completed+=len(indices)
            code='NO_OUTPUT' if not indices else 'CHANGED' if self.persistent.owner else 'REMOTE_SHARD'
            self.stats.record(code)
            if sample:
                self.examples[key]=dict(step=self.steps,read=facts)
            return logits
        except Exception as exc:
            self.first_failure=self.first_failure or str(exc)[:148]
            self.stats.record('FAILED',error=self.first_failure)
            raise
        finally:
            self.pending=self.thread=None

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    vocabulary=dict(member=self.member,rank=self.rank,owner=self.bound_owner,
                                    partition=self.partition,joined=self.joined,output_rows=self.result_rows,
                                    patch=self.persistent.profile))


class Q4Vocabulary(VocabularyBinding):
    model='q4'


class V41Vocabulary(VocabularyBinding):
    model='v41'
