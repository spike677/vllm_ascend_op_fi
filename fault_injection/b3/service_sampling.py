"""Service-scoped random sampling. Preserve the real RNG state transition and greedy decisions."""
from collections import Counter
import threading

from .quant_squeeze_v2 import SqueezeV2, require, _hash
from .service_catalogue import model_contract
from .service_sampling_cdf import CategoricalRead, random_rows
from .service_sampling_noise import DivisionRead, SelectionRead
from .service_sampling_ops import selected_rows
from .service_vocabulary_read import sample_rows


class Sampling(SqueezeV2):
    @staticmethod
    def operands(sampler):
        return dict(sampler=type(sampler).__module__+'.'+type(sampler).__qualname__,
                    transient=True, draws='framework')

    def _reader_binding(self,runner,measure):
        from .service_sampling_site import inspect_reader
        return inspect_reader(runner,self.model,measure=measure)

    def __init__(self, runner, module, ops, spec, *, measure=False):
        self._init_schedule(runner,module,ops,model_contract(spec,self.model),measure)
        self.root, self.leaf, self.original, self.reader = self._reader_binding(runner,measure)
        self.totals = Counter(valid=0,eligible=0,greedy=0,discarded=0,changed=0,mixed=0)
        self.selected = ()

    def bound(self):
        return (self.runner.sampler is self.module and
                self.root is (self.runner if self.model=='q4' else self.module) and
                all(getattr(o,k,None) is wrapper for o,k,wrapper,_,_ in self.pins) and
                self.reader() is self.original)

    def attach(self):
        require(not self.pins and not self.steps and self.bound(), 'SAMPLE_ATTACH')
        try:
            self._bind(self.root,'sample',self.sample)
            self._bind(self.leaf,self.leaf_name,self.consume)
        except Exception:
            self.detach()
            raise

    def sample(self, base, *args, **kwargs):
        require(self.thread is None and self.pending is None and self.frame is None,'SAMPLE_OVERLAP')
        self.thread = threading.get_ident()
        self.steps += 1
        try:
            require(self.bound(),'SAMPLE_BINDING')
            result, ids, valid, facts = self.invoke(base,*args,**kwargs)
            require(self.bound() and facts['restored'], 'SAMPLE_AFTER')
            n = len(valid)
            selected = facts['valid']
            m = len(selected)
            self.trace.update(repr((ids,valid)).encode())
            self.batches[str(n)+'-single'] += 1
            self.padding += len(ids)-n
            mixed = 0<m<n
            self.totals.update(valid=n,eligible=m,greedy=n-m,discarded=len(ids)-n,
                               changed=facts['changed'],mixed=int(mixed))
            self.completed += m
            key = str(n)+('-mixed' if mixed else '-random' if m else '-greedy')
            if self.measure and n<=8 and key not in self.examples:
                self.examples[key]=dict(step=self.steps, rows=list(valid),read=facts)
            self.stats.record('CHANGED' if facts['changed'] else 'SAME_VALUE' if m
                              else 'GREEDY' if n else 'NO_OUTPUT')
            return result
        except Exception as exc:
            self.first_failure = self.first_failure or str(exc)[:148]
            self.stats.record('FAILED',error=self.first_failure)
            raise
        finally:
            self.thread = self.pending = self.frame = None
            self.selected = ()

    def report(self):
        return dict(super().report(),role=self.spec.role.key,reader=self.spec.role.reader(self.model),
                    sampling=dict(**self.totals,operation=self.spec.mode,version=self.spec.version))


class Q4Sampling(Sampling):
    model='q4'
    leaf_name='gumbel_sample'

    def invoke(self, base, hidden_states, input_batch, *args, **kwargs):
        require(self.runner.batch_sharder is None and self.module.trace_replay_state is None
                and not input_batch.num_draft_tokens,'SAMPLE_CDF_BRANCH')
        ids,valid=sample_rows(input_batch)
        self.frame=CategoricalRead(input_batch,self.module.sampling_states,valid,
                                   self.spec.gain,self.measure)
        result=base(hidden_states,input_batch,*args,**kwargs)
        facts=self.frame.review(result[0],result[1])
        return result,ids,valid,facts

    def consume(self, base, *args, **kwargs):
        if self.thread!=threading.get_ident() or self.frame is None:
            return base(*args,**kwargs)
        from .bindings.guards import original
        require((original(base) is self.original or getattr(base, '_impl', None) is self.original)
                and self.reader() is self.original, 'SAMPLER_LEAF_DRIFT')
        return self.frame.call(base,*args,**kwargs)


class V41Sampling(Sampling):
    model='v41'
    leaf_name='random_sample'

    def invoke(self, base, logits, sampling_metadata, *args, **kwargs):
        meta=sampling_metadata
        batch=self.runner.input_batch
        count=int(self.runner.num_discarded_requests)
        require(0<=count<=batch.num_reqs and meta is batch.sampling_metadata
                and len(logits)==batch.num_reqs,'SAMPLE_BATCH')
        discard=tuple(map(int,self.runner.discard_request_indices.np[:count]))
        require(len(discard)==count,'SAMPLE_DISCARD_COUNT')
        ids,valid=sample_rows(batch,discard=discard)
        if meta.all_greedy:
            require(not meta.all_random,'SAMPLE_GREEDY_FLAGS')
            result=base(logits,meta,*args,**kwargs)
            return result,ids,valid,dict(rows=len(ids),valid=[],changed=0,restored=True,
                                          random=[False]*len(ids))
        mask=random_rows(meta.temperature,self.leaf._SAMPLING_EPS)
        require(len(mask)==len(ids) and bool(meta.all_random)==all(mask),'SAMPLE_RANDOM_FLAGS')
        self.selected=selected_rows(valid,mask)
        self.frame=SelectionRead(self.selected)
        with self.frame:
            result=base(logits,meta,*args,**kwargs)
        self.frame.review(result[0],mask)
        facts=self.pending.review(self.frame.random)
        facts.update(random=list(mask),restored=True)
        if self.measure:
            facts.update(chosen=_hash(result[0]),random_choices=_hash(self.frame.random))
        return result,ids,valid,facts

    def consume(self, base, probs, generators):
        if self.thread!=threading.get_ident() or self.frame is None:
            return base(probs,generators)
        require(self.pending is None and generators is self.runner.input_batch.sampling_metadata.generators,
                'SAMPLE_GENERATORS')
        self.pending=DivisionRead(probs,generators,self.selected,self.spec.gain,measure=self.measure)
        with self.pending:
            self.frame.random=base(probs,generators)
        return self.frame.random
