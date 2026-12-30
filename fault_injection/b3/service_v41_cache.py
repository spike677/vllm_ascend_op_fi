"""V4.1 uncompressed SWA. Change only a proven local publication, once per real write."""
from collections import Counter

from .quant import same
from .quant_squeeze_v2 import require, _hash
from .service_admission import location_identity
from .service_alias import equal_bits
from .service_catalogue import CONTRACTS, MAIN_CACHE, model_contract
from .service_swa_write import JointWrite
from .service_v41_alias import AliasReader, alias_candidate
from .service_v41_rotary import V41Rotary


class JointReader(AliasReader):
    def rotate(self,base,value,cos,sin,*a,**kw):
        state=self.live.pending
        if not self.in_step() or state is None or state['phase']!='ready':
            return base(value,cos,sin,*a,**kw)
        try:
            require(same(value,state['producer']) and not a and not kw.get('negate_sin')
                    and kw.get('rotary_mode')=='interleave'
                    and list(kw.get('partial_slice',()))==[state['rotary_start'],value.size(-1)]
                    and same(cos,state['original'][0]) and same(sin,state['original'][1]),
                    'TEXT_JOINT_ROTATION')
        except Exception as exc:
            self.failure(exc)
            return base(value,cos,sin,*a,**kw)
        result=base(value,cos,sin,*a,**kw)
        state.update(phase='rotated',value=value)
        return result

    def scatter(self,base,cache,idx,values):
        state=self.live.pending
        if self.in_step() and state is not None:
            try:
                require(state['phase']=='rotated' and same(cache,self.live.cache)
                        and same(values,state['value'][:,0,0]) and same(idx,state['swa'].slot_mapping),
                        'TEXT_JOINT_SCATTER')
                state['phase']='publishing'
            except Exception as exc:
                self.failure(exc)
        return base(cache,idx,values)

    def publish(self,base,cache,idx,updates):
        x=self.live
        state=x.pending
        if not self.in_step() or state is None or state['phase']!='publishing':
            return base(cache,idx,updates)
        try:
            require(same(cache,x.cache.squeeze(-2)) and
                    same(idx,state['swa'].slot_mapping[:state['shape']]) and
                    equal_bits(updates,state['value'][:,0,0]),'TEXT_JOINT_NATIVE')
            spans=state['info'][0]
            from .service_admission import runner_api
            if runner_api(x.runner)=='v2':
                rows=x.frame[0]
                require(rows['request_ids']==[s.sequence for s in spans],'TEXT_JOINT_BATCH')
                slots=[rows['request_to_state_slot'][s.sequence] for s in spans]
                lengths=x.runner.req_states.prompt_len.gpu[slots].cpu().tolist()
            else:
                batch=x.runner.input_batch
                require(list(batch.req_ids)==[s.sequence for s in spans],'TEXT_JOINT_BATCH')
                lengths=batch.num_prompt_tokens[:len(spans)].tolist()
            require(all(type(k) is int and k>0 for k in lengths),'TEXT_JOINT_PROMPT')
            write=JointWrite(x.spec,x.cache,idx,updates,state,lengths,x.records,x.fresh,measure=x.measure)
            if state['info'][-1]:
                state['source']=_hash(updates)
            write.seed()
            state.update(write=write,value=write.expected.view(-1,1,1,updates.shape[-1]))
        except Exception as exc:
            self.failure(exc)
            return base(cache,idx,updates)
        result=base(cache,write.indices,write.payload)
        state['phase']='scattered'
        return result

    def checked_read(self,base,state,query,*args,**kwargs):
        from .bindings.guards import observe
        def read(native,*a,**kw):
            return self._read(native,state,*a,**kw)
        return observe(self.live,'swa_read',read,base,(query,*args),kwargs)

    def _read(self,base,state,query,*args,**kwargs):
        write=state['write']
        if not write.tail:
            return base(query,*args,**kwargs)
        x=self.live
        from .service_tail import TailLease
        require(x.tail_lease is None and not x.first_failure and x.pending is state,
                'TEXT_SWA_TAIL_OWNER')
        lease=TailLease(x.cache,write.tail_targets,write.gain,measure=state['info'][-1])
        x.tail_lease=lease
        try:
            out=lease.call(lambda:base(query,*args,**kwargs))
        except Exception as exc:
            if lease.outstanding:
                raise RuntimeError('TEXT_SWA_TAIL_UNRESTORED') from exc
            raise
        finally:
            if not lease.outstanding:
                x.tail_lease=None
        write.counts.update(read_tail=len(lease.rows),restored_tail=len(lease.rows),
                            changed=len(lease.rows),changed_features=lease.changed)
        state['metrics'].update(changed=len(lease.rows),changed_rows=len(lease.rows),
                                changed_features=lease.changed)
        if state['info'][-1]:
            state['metrics'].update(reads=lease.entries,writes=dict(write.counts))
        return out

    def consume(self,base,q,*a,**kw):
        x=self.live
        state=x.pending
        if not self.in_step() or state is None:
            return base(q,*a,**kw)
        try:
            require(state['phase']=='reading','TEXT_JOINT_STREAM_ORDER')
            write=state['write']
            edges=write.joined(state['info'][-1])
            n=len(write.eligible)
            state['metrics'].update(changed=n,changed_rows=n)
            if state['info'][-1]:
                state['metrics'].update(reads=edges,writes=dict(write.counts),
                    submitted=_hash(write.payload),expected=_hash(write.expected))
        except Exception as exc:
            self.failure(exc)
            return base(q,*a,**kw)
        # The common reader validates the real stream-joined cache, page table,
        # causal band, query intervals and MLA completion before credit.
        result=super().consume(base,q,*a,**kw)
        if not x.first_failure:
            x.records=write.records
            x.totals.update(write.counts)
            x.published=True
        return result


# Native install compares the exact immutable contract object. Resolve the
# joint variants once for the registered recipes, never by user-supplied mode.
_JOINT_RECIPES = tuple((c, model_contract(c, 'v41')) for c in CONTRACTS.values()
                       if c.role is MAIN_CACHE)


def cache_contract(spec):
    for original, variant in _JOINT_RECIPES:
        if spec is original:
            return variant
    return model_contract(spec, 'v41')


class V41Cache(V41Rotary):
    def __init__(self,runner,module,ops,spec,*,measure=False):
        require(spec.role==MAIN_CACHE,'TEXT_JOINT_ROLE')
        super().__init__(runner,module,ops,cache_contract(spec),measure=measure)
        self.path=JointReader(self)
        self.tail_lease=None
        self.records={}
        self.fresh=set()
        self.totals=Counter()

    def execute(self,base,scheduler_output,*a,**kw):
        self.published=False
        try:
            self.fresh=set(scheduler_output.finished_req_ids)
            self.fresh.update(r.req_id for r in scheduler_output.scheduled_new_reqs)
        except (TypeError,AttributeError) as exc:
            self.path.failure(exc)
            self.records.clear()
        try:
            return super().execute(base,scheduler_output,*a,**kw)
        finally:
            if not self.published or self.first_failure:
                self.records.clear()
            self.fresh.clear()

    def detach(self):
        require(self.tail_lease is None or not self.tail_lease.outstanding,'TEXT_SWA_TAIL_UNRESTORED')
        super().detach()
        self.records.clear()
        self.fresh.clear()

    def report(self):
        return dict(super().report(),joint_cache=dict(self.totals),tracked=len(self.records))


def joint_candidate(runner,identity):
    facts,attn,_=alias_candidate(runner,identity)
    dispatch=dict(facts['dispatch'],consumer=MAIN_CACHE.reader('v41'),joint_kv=True,
                  partial_slice=[attn.nope_head_dim,attn.head_dim],replay=False)
    method=V41Cache.__name__
    proof=location_identity(identity,facts['site'],method,facts['ownership'],
                            dict(operands=facts['replica'],role=MAIN_CACHE.version,dispatch=dispatch))
    return dict(facts,method=method,role=MAIN_CACHE.key,dispatch=dispatch,witness=proof),attn,V41Cache
